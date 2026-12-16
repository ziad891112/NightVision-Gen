from pathlib import Path
import hashlib, io, json, time
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch
from inference import ROOT, MODELS, CLASSICAL, checkpoint_path, load_model, restore_full
from detection import detect_pair, weights_path
from classical import CLASSIC_FUNCS
from color import B_MODEL, ORIGINAL, NATURAL, CORRECT, RGB, LAB, POST_METHODS, postprocess

st.set_page_config(page_title="NightVision Gen",page_icon="🌙",layout="wide",initial_sidebar_state="collapsed")
st.markdown('<style>'+Path(__file__).with_name('styles.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
st.markdown('<div class="nvg-hero"><h1>NightVision <span>Gen</span></h1><p>Redonnez vie à vos images nocturnes.</p></div>',unsafe_allow_html=True)
CLASSIC_METHODS={CLASSICAL:CLASSIC_FUNCS['Gamma+CLAHE'],**{k:v for k,v in CLASSIC_FUNCS.items() if k!='Gamma+CLAHE'}}
MAIN={CLASSICAL:'Rapide',ORIGINAL:'Équilibré',NATURAL:'Naturel'}
DESCRIPTIONS={CLASSICAL:'Éclairage et contraste',ORIGINAL:'Couleurs plus fidèles',NATURAL:'Éclairage et préservation des détails'}
available=[k for k in MODELS if checkpoint_path(k).is_file()]
opts=[CLASSICAL]+([ORIGINAL,NATURAL] if B_MODEL in available else [])
all_opts=list(CLASSIC_METHODS)+available+([ORIGINAL,NATURAL,CORRECT,RGB,LAB] if B_MODEL in available else [])
archives={}
for label,(run,arch,ch,folder) in MODELS.items():
    d=ROOT/'results'/folder/run
    try:
        report=json.loads((d/'evaluation_protocol.json').read_text(encoding='utf-8'))
        if report.get('split')=='val' and report.get('run_id')==run: archives[label]=(d,report)
    except (OSError,ValueError): pass

def status(label):
    if label in archives: return f"Checkpoint sélectionné : {archives[label][1].get('best_step','?')}"
    return 'Résultat expérimental enregistré'

def show_result(r,prefix):
    if r is None: return
    before,after=r['original'],r['restored']
    left,right=st.columns(2)
    left.image(before,caption='Avant',use_container_width=True)
    right.image(after,caption='Après',use_container_width=True)
    with st.expander('Comparer avec un curseur'):
        percent=st.slider('Part de l’original (%)',0,100,50,key=prefix+'_slider')
        x=round(before.shape[1]*percent/100); mixed=after.copy(); mixed[:,:x]=before[:,:x]
        if 0<x<before.shape[1]: mixed[:,max(0,x-1):min(before.shape[1],x+1)]=255
        st.image(mixed,use_container_width=True)
    st.caption(f"{MAIN.get(r['method'],r['method'])} · {r['elapsed']:.2f} s")
    b=io.BytesIO(); Image.fromarray(after).save(b,format='PNG')
    st.download_button('Télécharger l’image',b.getvalue(),file_name='nightvision_restored.png',mime='image/png',key=prefix+'_download',use_container_width=True)

def run_restore(im,method,digest):
    prog=st.progress(0.,text='Amélioration en cours…'); t=time.perf_counter()
    try:
        if method in CLASSIC_METHODS: restored=CLASSIC_METHODS[method](im); prog.progress(1.)
        else:
            target=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            base=B_MODEL if method in POST_METHODS else method
            model,cfg,info=load_model(base,target)
            try: restored=restore_full(model,im,cfg,seed=42,progress=lambda v:prog.progress(v,text='Amélioration en cours…'))
            finally:
                del model
                if target.type=='cuda': torch.cuda.empty_cache()
            if method in POST_METHODS: restored=postprocess(method,im,restored)
        r=dict(digest=digest,original=im,restored=restored,method=method,elapsed=time.perf_counter()-t,detection=None)
        st.session_state['result']=r
        return r
    except Exception as exc:
        st.error(f'La restauration a échoué : {exc}'); return None
    finally: prog.empty()

restore_tab,detect_tab,science_tab,about_tab=st.tabs(['Restauration','Détection','Comparaison','À propos'])
with restore_tab:
    st.subheader('Améliorer une photo')
    uploaded=st.file_uploader('Importer votre image',type=['png','jpg','jpeg','webp'])
    im=None; digest=None
    if uploaded:
        try:
            raw=uploaded.getvalue(); digest=hashlib.sha256(raw).hexdigest()
            if len(raw)>15*1024*1024: raise ValueError('Image limitée à 15 Mio.')
            with Image.open(io.BytesIO(raw)) as src:
                if src.width*src.height>24_000_000: raise ValueError('Image limitée à 24 mégapixels.')
                src=ImageOps.exif_transpose(src).convert('RGB'); src.thumbnail((512,512),Image.Resampling.LANCZOS); im=np.array(src)
        except Exception as exc: st.error(str(exc)); digest=None
    r=st.session_state.get('result')
    if r is not None and r['digest']!=digest: st.session_state.pop('result',None); r=None
    method=st.radio('Mode de restauration',opts,format_func=lambda x: MAIN[x]+' — '+DESCRIPTIONS[x],horizontal=True)
    if st.button('Améliorer mon image',type='primary',disabled=im is None,use_container_width=True):
        r=run_restore(im,method,digest)
    if r is not None: show_result(r,'main')
    elif im is not None: st.image(im,caption='Votre photo',width=360)
    else: st.caption('Importez une photo pour commencer. Le traitement reste local sur votre ordinateur.')
with detect_tab:
    st.subheader('Objets visibles avant et après')
    r=st.session_state.get('result')
    if r is None: st.info('Améliorez d’abord une photo dans Restauration.')
    else:
        if st.button('Détecter les objets',type='primary',use_container_width=True):
            try:
                with st.spinner('Recherche des objets…'): r['detection']=detect_pair(r['original'],r['restored'],0.25)
            except Exception as exc: st.error(f'Détection impossible : {exc}')
        if r.get('detection') is not None:
            for col,(annotated,rows),label in zip(st.columns(2),r['detection'],['Avant','Après']):
                col.metric('Prédictions — '+label,len(rows)); col.image(annotated,use_container_width=True)
                if rows:
                    with col.expander('Détails'): st.dataframe(rows,hide_index=True,use_container_width=True)
        st.caption('La détection peut se tromper. Plus de prédictions ne signifie pas nécessairement plus d’objets correctement reconnus.')
with science_tab:
    st.subheader('Explorer les 24 méthodes')
    st.caption('Les méthodes sont disponibles selon les modèles installés. Importez une photo dans Restauration.')
    explore=st.selectbox('Méthode à essayer',all_opts)
    if st.button('Appliquer cette méthode',disabled=im is None,use_container_width=True):
        r=run_restore(im,explore,digest)
        if r is not None: st.rerun()
    r=st.session_state.get('result')
    if r is not None: show_result(r,'explore')
with science_tab:
    if st.checkbox("Consulter les résultats scientifiques et la galerie", value=False):
        st.subheader('Résultats des expériences')
        st.caption('Résultats enregistrés des notebooks 03 à 12 · aucun recalcul scientifique depuis cette page.')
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
            st.caption('104 paires de validation. Le test officiel LOL-v2 reste réservé au modèle B non corrigé. Deux corrections ont ensuite été évaluées sur ExDark à titre exploratoire.')
            pictures=sorted(fusion_dir.glob('comparison_*.png'))
            if (fusion_dir/'failure_example.png').is_file(): pictures.append(fusion_dir/'failure_example.png')
            if pictures:
                pic=st.selectbox('Comparaisons colorimétriques',pictures,format_func=lambda p:p.stem)
                st.image(str(pic),use_container_width=True)
        except (OSError,ValueError): st.info('Archives colorimétriques indisponibles.')
        evidence=Path(__file__).with_name('evidence')
        def read_table(name):
            return pd.read_csv(evidence/name)
        st.markdown('#### Test officiel LOL-v2 — 100 paires')
        lol=read_table('lol_metrics.csv')
        tab=lol[lol.metric.isin(['PSNR','SSIM','LPIPS','MSE','MAE'])].pivot(index='method',columns='metric',values='mean').reindex(['Low','Gamma','CLAHE','Gamma+CLAHE','Best'])
        tab=tab.rename(index={'Best':'B (Best)'}).reindex(columns=['PSNR','SSIM','LPIPS','MSE','MAE'])
        st.dataframe(tab.round(5),use_container_width=True)
        st.caption('PSNR et SSIM : plus haut = mieux ; LPIPS, MSE et MAE : plus bas = mieux. Aucun score de test LOL-v2 pour les corrections.')
        st.markdown('#### ExDark — 1 000 images, 3 229 objets annotés')
        ex=read_table('exdark_complement.csv').set_index('method')
        ex=ex.rename(index={'Best':'B (Best)'})
        cols=['mAP50','mAP50_95','precision','recall','F1','AR100']
        st.dataframe((ex[cols]*100).round(2),use_container_width=True)
        st.bar_chart(ex[['mAP50','recall','F1']]*100)
        st.caption('Pourcentages. Low, Gamma+CLAHE et B : protocole officiel (08). Les deux corrections : expérience exploratoire (11), après consultation du test, sans nouveau DDIM.')
        st.caption('LAB Fusion Denoise améliore B, mais ne dépasse pas Low en mAP. La petite différence face à Gamma+CLAHE ne démontre pas une supériorité statistique.')
        with st.expander('Résultats par classe — ExDark'):
            st.dataframe(read_table('exdark_classes.csv'),use_container_width=True,hide_index=True)
        st.markdown('#### Généralisation — 10 photos externes, 24 conditions')
        real=read_table('real_world_metrics.csv').set_index('method')
        st.dataframe(real[['total_detections','dark_pixels','saturation','restore_seconds']].assign(dark_pixels=lambda x:x.dark_pixels*100,saturation=lambda x:x.saturation*100).rename(columns={'total_detections':'Boîtes YOLO','dark_pixels':'Pixels sombres (%)','saturation':'Saturation (%)','restore_seconds':'Restauration (s)'}).round(4),use_container_width=True)
        st.bar_chart(real['total_detections'])
        st.caption('Aucune annotation ni référence GT : les nombres de boîtes ne mesurent ni le mAP ni le rappel ; PSNR/SSIM/LPIPS non calculables. Aucun doublon détecté selon SHA-256/pHash. Observations visuelles qualitatives, sans notation indépendante.')
        with st.expander('Galerie des résultats enregistrés — sans inférence'):
            choices={}
            for folder in ['real_world_generalization_all','exdark_color_complement','exdark_final','final_evaluation']:
                base=ROOT/'results'/folder
                if base.is_dir():
                    candidates=list(base.glob('*.png'))+list((base/'figures').glob('*.png'))
                    for f in sorted(candidates): choices[f'{folder} / {f.name}']=f
            if choices:
                selected=st.selectbox('Planche expérimentale',list(choices),key='gallery_final')
                st.image(str(choices[selected]),use_container_width=True)
            else: st.info('Les figures locales ne sont pas présentes. Les tableaux archivés restent disponibles.')
        with st.expander('Notre démarche scientifique'):
            st.write('A : DDPM conditionnel. B : A + Retinex. C : B + perte de contours. D : B + perte chromatique. Les méthodes classiques restent des références indépendantes. Les cinq corrections utilisent B sans réentraînement.')
            st.write('Les mesures ci-dessus sont issues des archives expérimentales. La démonstration interactive redimensionne éventuellement les images et utilise des paramètres de démonstration fixes ; elle ne constitue pas un nouveau test officiel.')
with about_tab:
    st.subheader('NightVision Gen')
    st.write('Projet académique de restauration d’images nocturnes par diffusion conditionnelle guidée par Retinex, avec détection d’objets.')
    st.write('EMSI Marrakech · 5IIR IA-DATA G3 · IA générative visuelle · 2026–2027')
    st.write('Ziad Ouizid · Nada El Ayadi · Oussama Lafouyri · Zakaria Ouahdani')
    st.markdown('[Code et notebooks GitHub](https://github.com/ziad891112/NightVision-Gen)')
    with st.expander('Informations techniques'):
        st.write('Calcul automatique sur CUDA si disponible, sinon CPU. Démonstration : dimension maximale 512 px, graine 42, YOLOv8n CPU et confiance 0,25. Ces paramètres de démonstration ne remplacent pas les tests officiels.')
        st.caption(f'{len(available)}/4 checkpoints disponibles · CUDA : {torch.cuda.is_available()}')
        st.write('Les cinq corrections utilisent le modèle B sans réentraînement. Les évaluations ExDark complémentaires et les photos externes sont exploratoires.')
