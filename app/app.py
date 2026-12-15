from pathlib import Path
import hashlib, io, json, time
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from inference import ROOT, MODELS, CLASSICAL, checkpoint_path, illumination, gamma_clahe, load_model, restore_full
from detection import detect_pair
from color import B_MODEL, ORIGINAL, NATURAL, CORRECT, RGB, LAB, POST_METHODS, postprocess

st.set_page_config(page_title='NightVision Gen',page_icon='🌙',layout='wide')
st.markdown('<style>'+Path(__file__).with_name('styles.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
st.markdown('''<div class="nvg-hero"><div class="eyebrow">VISION ARTIFICIELLE · IA GÉNÉRATIVE</div><h1>NightVision <span>Gen</span></h1><p>Révélez les détails cachés dans l’obscurité.</p><div class="nvg-tags">Restauration d’images &nbsp; / &nbsp; Diffusion + Retinex &nbsp; / &nbsp; Détection d’objets</div></div>''',unsafe_allow_html=True)

available=[k for k in MODELS if checkpoint_path(k).is_file()]
archives={}
for label,(run,arch,ch,folder) in MODELS.items():
    d=ROOT/'results'/folder/run
    try:
        report=json.loads((d/'evaluation_protocol.json').read_text(encoding='utf-8'))
        if report.get('split')=='val' and report.get('run_id')==run:
            archives[label]=(d,report)
    except (OSError,ValueError): pass

def status(label):
    if label==CLASSICAL: return 'Traitement classique, sans IA'
    if label in POST_METHODS: return 'Post-traitement du modèle B · résultats exploratoires sur la validation uniquement' 
    if label in archives:
        d,r=archives[label]
        return f"Entraînement : {r.get('steps_completed','?'):,} steps · checkpoint sélectionné : {r.get('best_step','?'):,}" if isinstance(r.get('steps_completed'),int) and isinstance(r.get('best_step'),int) else 'Évaluation de validation disponible'
    return 'Checkpoint présent, entraînement complet non confirmé'

with st.sidebar:
    st.subheader('Options avancées')
    safe=st.checkbox('Calcul scientifique en cours — mode protégé',value=True,help='Laisse activé pendant ExDark ou un entraînement. Seul Gamma + CLAHE est autorisé pour une nouvelle restauration.')
    if safe: st.caption('Mode protégé : galerie et Gamma + CLAHE disponibles. Aucun DDPM ni YOLO lancé par cette interface.')
    advanced=st.checkbox('Afficher toutes les méthodes',value=False,help='Modèles A à D et variantes exploratoires.')
    device=st.radio('Calcul DDPM',['CPU','CUDA (GPU)'],index=0,disabled=safe)
    max_side=st.select_slider('Dimension maximale',options=[256,384,512,768,1024],value=512)
    seed=st.number_input('Graine',min_value=0,max_value=2147483647,value=42,step=1)
    conf=st.slider('Confiance YOLO',0.05,0.95,0.25,0.05)
    st.caption('DDIM : 50 pas selon la configuration du checkpoint. YOLO : CPU, poids COCO gelés.')
    st.divider(); st.caption('EMSI Marrakech · IA générative visuelle')
    st.caption('Ziad Ouizid · Nada El Ayadi · Oussama Lafouyri · Zakaria Ouahdani')

restore_tab,detect_tab,science_tab=st.tabs(['01  Restaurer','02  Détecter les objets','03  Résultats scientifiques'])

def compare(before,after,key):
    left,right=st.columns(2)
    left.image(before,caption='AVANT · Image sombre',use_container_width=True)
    right.image(after,caption='APRÈS · Image restaurée',use_container_width=True)
    with st.expander('Comparer avec un curseur'):
        p=st.slider('Part de l’image originale (%)',0,100,50,key=key)
        w=before.shape[1]; x=round(w*p/100)
        mixed=after.copy(); mixed[:,:x]=before[:,:x]
        if 0<x<w: mixed[:,max(0,x-1):min(w,x+1)]=[255,255,255]
        st.image(mixed,caption='Original à gauche · Restauration à droite',use_container_width=True)

with restore_tab:
    st.subheader('Améliorer une image')
    if safe: st.info('Mode protégé : test classique sur CPU. Désactive le mode protégé après la fin du calcul scientifique pour essayer les DDPM.')
    uploaded=st.file_uploader('1. Choisir une image sombre',type=['png','jpg','jpeg','webp'])
    opts=[CLASSICAL]
    if not safe:
        if B_MODEL in available: opts += [ORIGINAL,NATURAL]
        if advanced:
            opts += available
            if B_MODEL in available: opts += [CORRECT,RGB,LAB]
    method=st.selectbox('2. Choisir la méthode',opts,index=0,key='method_safe' if safe else ('method_advanced' if advanced else 'method_live'),format_func=lambda x: 'Rapide — Gamma + CLAHE' if x==CLASSICAL else x)
    base_method=B_MODEL if method in POST_METHODS else method
    st.caption(status(method))
    im=None; key=None
    if uploaded:
        try:
            raw=uploaded.getvalue()
            with Image.open(io.BytesIO(raw)) as src:
                if src.width*src.height>24_000_000: raise ValueError('Limite : 24 mégapixels.')
                src=ImageOps.exif_transpose(src).convert('RGB'); original_size=src.size
                src.thumbnail((max_side,max_side),Image.Resampling.LANCZOS); im=np.array(src)
            stamp=checkpoint_path(base_method).stat().st_mtime_ns if method!=CLASSICAL else None
            key=(hashlib.sha256(raw).hexdigest(),method,device,int(seed),max_side,stamp)
            st.caption(f'Résolution de traitement : {im.shape[1]} × {im.shape[0]} px (original : {original_size[0]} × {original_size[1]} px)')
        except Exception as exc: st.error(f'Image ou checkpoint inaccessible : {exc}'); im=None
    if st.button('3. Améliorer mon image',type='primary',use_container_width=True,disabled=im is None):
        st.session_state.pop('result',None)
        try:
            info=None; t=time.perf_counter(); prog=st.progress(0.,text='Restauration en cours…')
            if method==CLASSICAL: restored=gamma_clahe(im); prog.progress(1.)
            else:
                import torch
                target=torch.device('cuda' if device.startswith('CUDA') else 'cpu')
                if target.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA indisponible.')
                model,cfg,info=load_model(base_method,target)
                try: restored=restore_full(model,im,cfg,seed=int(seed),progress=lambda p:prog.progress(p,text='Restauration DDIM…'))
                finally:
                    del model
                    if target.type=='cuda': torch.cuda.empty_cache()
            if method in POST_METHODS: restored=postprocess(method,im,restored)
            prog.empty(); st.session_state.result=dict(key=key,original=im,restored=restored,elapsed=time.perf_counter()-t,info=info,method=method,detection=None)
        except Exception as exc: st.error(f'Restauration impossible : {exc}')
    r=st.session_state.get('result')
    active=r if r and key is not None and r['key']==key else None
    if active:
        st.divider(); compare(active['original'],active['restored'],'compare_live')
        c1,c2=st.columns(2); c1.metric('Temps de restauration',f"{active['elapsed']:.2f} s"); c2.metric('Méthode',active['method'])
        buf=io.BytesIO(); Image.fromarray(active['restored']).save(buf,format='PNG')
        st.download_button('Télécharger mon image',buf.getvalue(),file_name='nightvision_restored.png',mime='image/png',use_container_width=True)
        if active['info']: st.caption(f"Checkpoint : {active['info']['run']} · step {active['info']['step']:,}")
        with st.expander('Comprendre la restauration : carte Retinex'):
            st.image(illumination(active['original']),caption='Estimation de l’illumination (max RGB lissé)',clamp=True,use_container_width=True)
            st.caption('Cette carte conditionne B, C et D ; elle ne conditionne pas A ni Gamma + CLAHE.')
        st.caption('Pour analyser les objets visibles, ouvre l’onglet 02.')
    elif im is not None:
        st.image(im,caption='Image importée',width=360)
    else:
        st.markdown('#### Découvrez le résultat sans lancer de calcul')
        fusion=ROOT/'results'/'color_fusion_validation'/'comparison_1.png'
        if fusion.is_file(): st.image(str(fusion),caption='Comparaison des huit méthodes · validation LOL-v2 · sans nouveau calcul',use_container_width=True)
        demo=next(((l,d) for l,(d,rep) in archives.items() if l.startswith('B —') and (d/'comparison_visual_1.png').is_file()),None)
        if demo and not fusion.is_file():
            st.image(str(demo[1]/'comparison_visual_1.png'),caption='Exemple expérimental B · validation LOL-v2 · archive enregistrée',use_container_width=True)
        elif not fusion.is_file(): st.caption('Les exemples apparaîtront automatiquement lorsque les archives de validation seront présentes.')

with detect_tab:
    st.subheader('Voir ce que le détecteur reconnaît')
    st.caption('Même YOLO COCO, mêmes paramètres, sur l’original et sur sa restauration.')
    if not active: st.info('Restaure d’abord une image dans l’onglet 01.')
    else:
        if safe: st.info('Désactive le mode protégé après la fin du calcul pour lancer YOLO.')
        if st.button('Détecter les objets avant / après',type='primary',use_container_width=True,disabled=safe):
            try:
                with st.spinner('Détection YOLO sur CPU…'):
                    active['detection']=(float(conf),detect_pair(active['original'],active['restored'],conf))
            except Exception as exc: st.error(f'Détection indisponible : {exc}')
        if active.get('detection') and active['detection'][0]==float(conf):
            cols=st.columns(2)
            for col,(annotated,rows),label in zip(cols,active['detection'][1],['Avant','Après']):
                col.metric('Objets détectés — '+label,len(rows)); col.image(annotated,use_container_width=True)
                if rows:
                    with col.expander('Détail des détections'): st.dataframe(rows,use_container_width=True,hide_index=True)
        st.caption('Les nombres d’objets ne prouvent pas une amélioration de précision. Le mAP et le rappel nécessitent les annotations ExDark.')

with science_tab:
    st.subheader('Les preuves expérimentales')
    st.caption('Archives réelles de validation LOL-v2, pas de calcul GPU ni accès au test officiel.')
    rows=[]; classical_added=False
    import pandas as pd
    for label,(d,rep) in archives.items():
        try:
            df=pd.read_csv(d/'ranking.csv'); n=rep.get('n_pairs','?')
            for _,row in df.iterrows():
                name=str(row['method']); is_ddpm='DDPM' in name.upper()
                if not is_ddpm and (classical_added or name not in ['Low','Gamma+CLAHE','Gamma','CLAHE','HE']): continue
                rows.append({'Méthode': label if is_ddpm else name,'PSNR (dB)':round(float(row['PSNR']),3),'SSIM':round(float(row['SSIM']),4),'Paires':n,'Steps':rep.get('steps_completed') if is_ddpm else None})
            classical_added=True
        except (OSError,ValueError,KeyError): pass
    if rows:
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        st.caption('PSNR et SSIM : plus haut = mieux. Les scores sont ceux des archives, pas de l’image importée.')
    if archives:
        label=st.selectbox('Explorer les résultats d’un modèle',list(archives))
        d,rep=archives[label]; st.caption(status(label))
        figs=sorted(d.glob('comparison_visual_*.png'))+[p for p in [d/'failure_example.png',d/'loss_curves.png'] if p.is_file()]
        if figs:
            fig=st.selectbox('Exemple ou graphique',figs,format_func=lambda p: p.stem.replace('comparison_visual_','Comparaison ').replace('failure_example','Cas d’échec').replace('loss_curves','Courbes d’apprentissage'))
            st.image(str(fig),use_container_width=True)
    else: st.info('Les archives de validation ne sont pas encore disponibles à leur emplacement attendu.')
    st.markdown('#### Corrections colorimétriques — validation')
    fusion_dir=ROOT/'results'/'color_fusion_validation'
    try:
        f=pd.read_csv(fusion_dir/'ranking.csv')
        st.dataframe(f,use_container_width=True,hide_index=True)
        st.caption('104 paires de validation. Ces variantes exploratoires ne sont pas évaluées sur le test officiel ni sur ExDark.')
        pictures=sorted(fusion_dir.glob('comparison_*.png'))
        if (fusion_dir/'failure_example.png').is_file(): pictures.append(fusion_dir/'failure_example.png')
        if pictures:
            pic=st.selectbox('Comparaisons colorimétriques',pictures,format_func=lambda p:p.stem)
            st.image(str(pic),use_container_width=True)
    except (OSError,ValueError): st.info('Archives colorimétriques indisponibles.')
    st.markdown('#### Test officiel LOL-v2 — modèle B non corrigé')
    st.table(pd.DataFrame([{'Méthode':'Gamma + CLAHE','PSNR':18.73093,'SSIM':0.61306,'LPIPS':0.36282},{'Méthode':'B (Best)','PSNR':13.60495,'SSIM':0.64819,'LPIPS':0.58944}]))
    st.caption('100 paires de test. Les scores du modèle B corrigé ne sont pas connus sur ce test.')
    with st.expander('Notre démarche scientifique'):
        st.write('A : DDPM conditionné par l’image sombre. B : A + carte d’illumination Retinex. C : B + perte de conservation des contours. D : variante exploratoire avec perte de couleur. Gamma + CLAHE est une référence classique indépendante.')
        st.write('LOL-v2 : fidélité à la référence. ExDark : utilité pour la détection, avec le même détecteur gelé. Les résultats de test et de détection ne sont pas inventés dans cette interface.')
