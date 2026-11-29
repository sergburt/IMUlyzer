"""Assemble a new, disposable full package. Never write to the input library.

Internal preparation: explicit inventory/seed manifests are required. No network
fetch, inference, licence acceptance, publication, or original-session save.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

APP = Path(__file__).resolve().parents[1]
REPO = APP.parent
SID = '050934a8-cf15-4f5c-a61f-cfbc17a586c5'
ARTWORK_POLICY = APP/'release/article-artwork-1.0.0.json'

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
def owned(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()) or p == root.resolve(): raise ValueError('Escaped path: '+str(name))
    return p
def cp(src, dst, expected=None):
    if src.is_symlink() or src.is_junction() or not src.is_file(): raise ValueError('Invalid input '+str(src))
    h = sha(src)
    if expected and h != expected: raise ValueError('Input changed: '+str(src))
    if dst.exists():
        if sha(dst) != h: raise ValueError('Copy collision: '+str(dst))
        return h
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    if sha(dst) != h: raise ValueError('Copy mismatch: '+str(dst))
    return h
def tree(src, dst):
    for f in sorted(src.rglob('*')):
        if f.is_symlink() or f.is_junction(): raise ValueError('Linked tree input: '+str(f))
        if f.is_file() and not any(s in f.parts for s in ('.git','__pycache__')):
            cp(f, dst/f.relative_to(src))

def relocate_locators(document, mapping, annotation=False):
    """Edit known mutable locator fields, never hashed provenance recursively."""
    changes=[]
    def visit(obj, parts=()):
        if not isinstance(obj, dict): return
        for key, value in obj.items():
            trail=parts+(key,)
            if key in {'synchronization','bundle_manifest','tracking_backend_identity','timing_sensitivity','supplementary_artifacts','analysis_figure_artifacts'}: continue
            permitted = (key in {'source_video','source_path','step_path'} if annotation else
                (key=='source_video' or trail[:2]==('domain','trial_sources') and key=='path' or
                 trail==('domain','context_video','path') or
                 trail[:3]==('settings','_processing_video_segments','sources') or
                 trail==('settings','video_tracking','source_combo','data')))
            if permitted and isinstance(value,str) and value.replace('\\','/').casefold() in mapping:
                new=mapping[value.replace('\\','/').casefold()]
                obj[key]=new;changes.append({'field':'/'+ '/'.join(trail),'from':value,'to':new})
            elif isinstance(value,dict):visit(value,trail)
    visit(document)
    if not annotation:
        trials = document.get('settings', {}).get('_processing_video_segments') or {}
        for trial, bounds in trials.get('segments', {}).items():
            for old in list(bounds):
                new = mapping.get(old.replace('\\', '/').casefold())
                if new is None or new == old:
                    continue
                if new in bounds and bounds[new] != bounds[old]:
                    raise ValueError(f'Conflicting segment starts for {trial} and {new}')
                bounds[new] = bounds.pop(old)
                changes.append({'field': f'/settings/_processing_video_segments/segments/{trial}',
                                'from': old, 'to': new})
    return changes

def retained_directories(payload):
    records = payload["video"].get("retained_video_sources", {})
    return {f"video_sources/{digest}": f"v/{i:04d}" for i, digest in enumerate(sorted(records))}


def compact_snapshot(snapshot):
    payload = read(snapshot / "payload.json")
    manifest = read(snapshot / "manifest.json")
    for old, new in retained_directories(payload).items():
        digest = old.split("/")[1]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid retained video identity")
        record = payload["video"]["retained_video_sources"][digest]
        if record["directory"] != old:
            raise ValueError("Unexpected retained video directory")
        target = owned(snapshot, new)
        target.parent.mkdir(exist_ok=True)
        owned(snapshot, old).rename(target)
        record["directory"] = new
        for key in list(manifest["files"]):
            if key.startswith(old + "/"):
                manifest["files"][new + key[len(old):]] = manifest["files"].pop(key)
    write(snapshot / "payload.json", payload)
    p = snapshot / "payload.json"
    manifest["files"]["payload.json"].update(size=p.stat().st_size, sha256=sha(p))
    write(snapshot / "manifest.json", manifest)


def compact_notice_mirror(root):
    parent = root / "app/licensing/licenses/full-build/retained-evidence/application-native"
    origin = parent / "embedded-notice-supplement/openxr"
    if origin.is_dir():
        target = parent / "notices/xr"
        target.parent.mkdir(exist_ok=True)
        origin.rename(target)


def check_tiffs(folder, expected):
    found = {p.name for p in folder.iterdir() if p.suffix.lower() in {'.tiff', '.tif'}}
    if found != set(expected):
        raise ValueError(f'TIFF selection differs in {folder}: {sorted(found ^ set(expected))}')
    for name, checksum in expected.items():
        p = folder/name
        if not p.is_file() or p.is_symlink() or sha(p) != checksum:
            raise ValueError(f'TIFF checksum mismatch: {p}')


def article_selection(final, export):
    policy = read(ARTWORK_POLICY)
    main = {name: row['sha256'] for name, row in policy['main'].items()}
    supp = policy['supplementary']
    if set(main) != {f'Figure_{i}.tiff' for i in range(1, 11)} or set(supp) != {f'Figure_S{i}.tiff' for i in range(1, 13)}:
        raise ValueError('Invalid 1.0.0 release artwork policy')
    check_tiffs(final, main)
    article = export/'Article'
    check_tiffs(article, {n:h for n,h in main.items() if n != 'Figure_1.tiff'})
    check_tiffs(article/'Supplementary', supp)
    manifest = article/'manifest.json'
    if sha(manifest) != policy['article_manifest_sha256']:
        raise ValueError('Wrong manuscript export manifest')
    # These destinations are relative to results/. Keep the authoritative main
    # TIFFs separate from the older export embedded in the immutable session.
    files = [('Article/'+n, final/n, h) for n,h in main.items()]
    files += [('Article/Supplementary/'+n, article/'Supplementary'/n, h) for n,h in supp.items()]
    for entry in read(manifest)['figures']:
        for key in ('measurements', 'source'):
            if key in entry:
                name = entry[key]
                files.append((name, owned(export, name), entry[key+'_sha256']))
    files.append(('article-export-manifest.json', manifest, policy['article_manifest_sha256']))
    analysis = export/'manifest.json'
    if sha(analysis) != policy['analysis_manifest_sha256']:
        raise ValueError('Wrong Analysis export manifest')
    files.append(('analysis-export-manifest.json', analysis, policy['analysis_manifest_sha256']))
    for entry in read(analysis)['figures']:
        for name, checksum in entry['sha256'].items():
            relative = entry['directory'] + '/' + name
            files.append((relative, owned(export, relative), checksum))
    return files


def parameter_selection(folder):
    from cervical_imu_lab.services.manuscript.parameter_results import snapshot
    receipt, provenance, settings = snapshot(folder)
    policy = read(ARTWORK_POLICY)
    if (provenance['run_id'], provenance['publication_sha256']) != (policy['run_id'], policy['run_sha256']):
        raise ValueError('Parameter results belong to another run')
    files = dict(policy['parameter_metadata_sha256'])
    if any(sha(folder/n) != h for n,h in files.items()):
        raise ValueError('Parameter metadata differ from the article-used evidence')
    files.update({f"native/{s['id']}.npz":receipt['output_hashes'][s['id']] for s in settings})
    return files


def release_inputs(inventory):
    rows = read(inventory/'study-candidate-allowlist.json')['files']
    selected = []
    for row in rows:
        if row['role'] == 'legacy_deidentified_video_referenced_by_config':
            continue
        if row['destination_relative'] == 'app/config/trials.json':
            config = APP/'config/trials.json'
            if sha(config) != 'a66f076a80c436f410ac7f29588cd8c97e699e3a8e43e5ce98903740385fae01':
                raise ValueError('Public MOV configuration changed; review input selection')
            row = dict(row, sha256=sha(config), bytes=config.stat().st_size)
        selected.append(row)
    return selected


def prepare(root, evidence, inventory, build, final, export, parameters):
    if root.exists(): raise FileExistsError('New output required: '+str(root))
    if root == REPO or REPO.is_relative_to(root): raise ValueError('Output contains original workspace')
    if shutil.disk_usage(root.parent).free < 35_000_000_000: raise ValueError('Need 35 GB free')
    plan=read(inventory/'full-package-plan.json')
    original=APP/'Sessions Library/items'/SID
    current=read(original/'CURRENT.json')
    if current != plan['session']['current']: raise ValueError('Session advanced; refresh reviewed selection')
    snapshot=original/'snapshots'/f"{current['revision']:08d}"
    if sha(snapshot/'payload.json')!=plan['session']['payload_sha256']: raise ValueError('Payload changed')
    if sha(snapshot/'manifest.json')!=plan['session']['snapshot_manifest_sha256']: raise ValueError('Snapshot changed')
    selected = article_selection(final, export)
    parameter_files = parameter_selection(parameters)
    root.mkdir(parents=True);evidence.mkdir(parents=True,exist_ok=True)
    write(root/'ASSEMBLY_STATUS.json',{'status':'preparing','publication_authorized':False})
    input_rows=release_inputs(inventory);mapping={}
    for r in input_rows:
        src=owned(REPO,r['source_relative']);dst=owned(root,r['destination_relative'])
        cp(src,dst,r['sha256']);mapping[str(src).replace('\\','/').casefold()]=r['destination_relative']
    write(root/'study/INPUT_MANIFEST.json',{'files':input_rows})
    dstitem=root/'Sessions Library/items'/SID;dstsnap=dstitem/'snapshots'/snapshot.name
    for name in ('session.json','CURRENT.json'):cp(original/name,dstitem/name)
    records=read(inventory/'session-files.json')
    for r in records:cp(owned(snapshot,r['path']),owned(dstsnap,r['path']),r['sha256'])
    edits=[]
    for src in [snapshot/'payload.json',*snapshot.rglob('video_annotation.json')]:
        relative=src.relative_to(snapshot);target=dstsnap/relative;obj=read(src)
        changes=relocate_locators(obj,mapping,annotation=src.name=='video_annotation.json')
        if changes:write(target,obj);edits.append({'file':relative.as_posix(),'fields':changes})
    manifest=read(dstsnap/'manifest.json');manifest['parent_revision']=0
    for name,r in manifest['files'].items():
        p=owned(dstsnap,name);r.update(size=p.stat().st_size,sha256=sha(p))
    write(dstsnap/'manifest.json',manifest)
    write(root/'Sessions Library/last_saved.json',{'session_id':SID})
    # Original numeric bundles and all non-locator JSON remain byte-identical.
    changed={e['file'] for e in edits}|{'manifest.json'}
    for r in records:
        if r['path'] not in changed and sha(dstsnap/r['path'])!=r['sha256']:raise ValueError('Result altered')
    write(evidence/'session-relocation.json',{'original_snapshot':str(snapshot),'session_id':SID,'revision':current['revision'],'edits':edits,'unchanged_files':len(records)-len(changed),'original_files':records})
    compact_snapshot(dstsnap)
    with zipfile.ZipFile(root/'study/Public-reference.imusession.zip','x',zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in sorted(dstitem.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(dstitem).as_posix())
    payload=read(dstsnap/'payload.json');receipt=payload['exports'][0]
    # Saved exports have flattened filenames. Preserve all bytes, and expose
    # Article names separately; don't collide repeated figure.png names.
    exports=[]
    for i,(name,rel) in enumerate(zip(receipt['original_names'],receipt['files'])):
        dest=f'results/Saved-export/{i:03d}-{Path(name).name}'
        cp(dstsnap/rel,owned(root,dest),receipt['file_hashes'][rel]);exports.append({'path':dest,'original_name':name,'snapshot_file':rel,'sha256':sha(root/dest)})
    for name,source,checksum in selected:
        dest='results/'+name
        cp(source,owned(root,dest),checksum)
        exports.append({'path':dest,'sha256':checksum,'selection':'release artwork and measurements'})
    write(root/'results/EXPORT_INDEX.json',{'historical_snapshot_receipt':receipt,'files':exports})
    for name,checksum in parameter_files.items():
        cp(owned(parameters,name),root/'article-parameter-results'/read(ARTWORK_POLICY)['run_sha256']/name,checksum)
    saved_results=read(inventory/'results-verification.json')
    saved_results['historical_snapshot_artwork']={k:saved_results.pop(k) for k in (
        'article_main_tiffs','article_supplementary_tiffs','article_formats')}
    saved_results.update(article_main_tiffs=10,article_supplementary_tiffs=12,article_index='results/EXPORT_INDEX.json')
    write(root/'study/RESULTS_INDEX.json',saved_results)
    print('Study, revision and all saved export files staged',flush=True)
    protocol=ast.parse((APP/'src/cervical_imu_lab/video/backends/neural_protocol.py').read_text())
    worker=next(ast.literal_eval(n.value) for n in protocol.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='WORKER_SOURCE_FILES' for t in n.targets))
    for profile in ('torch','jax'):
        target=root/'neural/profiles'/profile;old=APP/'artifacts/neural-release-candidate-20260930/profiles'/profile
        archive=old/'python-embed.zip';cp(archive,target/'python-embed.zip',read(old/'candidate.json')['python_archive_sha256'])
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                dst=owned(target/'python',member.filename)
                if member.is_dir():dst.mkdir(parents=True,exist_ok=True)
                else:dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(z.read(member))
        seed=read(build/f'{profile}-seed-manifest.json');site=build/'environments'/profile/'Lib/site-packages'
        for r in seed['files']:cp(owned(site,r['path']),owned(target/'python/Lib/site-packages',r['path']),r['sha256'])
        tree(build/'upstream'/profile/'tapnet',target/'tapnet')
        for name in worker:cp(owned(APP/'src',name),owned(target/'worker_source',name))
        (target/'python/python312._pth').write_text('python312.zip\n.\nLib/site-packages\n../worker_source\n../tapnet\nimport site\n',encoding='utf-8')
        write(target/'PROFILE.json',{'python':'3.12.10','components':seed['components'],'interpreter_archive_sha256':sha(archive),'seed_manifest_sha256':sha(build/f'{profile}-seed-manifest.json'),'worker_files':worker,'standalone_interpreter':True})
        print(profile+' standalone profile staged',flush=True)
    registrations=read(inventory/'tracking-runtime-inventory.json')['registrations']
    planned=read(inventory/'tracking-package-plan.json')['registrations'];models=[]
    for r in planned:
        if r['disposition']!='required_full_tap':continue
        source=next(x for x in registrations if x['registration'].replace('\\','/').endswith('/'+r['registration_relative']))
        original_manifest=Path(source['registration']);cp_checkpoint=source['declared'];p=dict(cp_checkpoint)
        if sha(original_manifest)!=r['manifest_sha256_observed']:raise ValueError('Registration changed')
        cp(Path(p['checkpoint_path']),root/'neural/checkpoints'/r['checkpoint_name'],r['checkpoint_sha256'])
        prefix='../../profiles/'+r['profile']
        p.update(python_executable=prefix+'/python/python.exe',worker_script=prefix+'/worker_source/cervical_imu_lab/video/backends/neural_worker.py',repository_root=prefix+'/tapnet',checkpoint_path='../../checkpoints/'+r['checkpoint_name'])
        p['model_options']=dict(p['model_options']);p['model_options'].pop('installation_smoke_report',None)
        p['package_status']='IMUlyzer 1.0.0 local portable'
        write(root/'neural/runtimes'/r['registration_relative'],p);models.append(r)
    assert len(models)==8
    write(root/'neural/MODELS.json',{'models':models,'excluded':['CoTracker3','SpatialTrackerV2'],'new_inference_qualification':False})
    tree(APP/'licensing/build-candidate-20261101',root/'source/third-party')
    write(evidence/'prepared.json',{'root':str(root),'session':plan['session'],'inputs':len(input_rows),'models':len(models),'results_changed':False,'published':False})
    print('Eight checkpoints, standalone profiles and component sources ready',flush=True)

def finish(root,evidence,bundle,pdf_sources):
    if (root/'IMUlyzer.exe').exists():raise FileExistsError('Integration already completed')
    tree(bundle,root/'app')
    licence=root/'source/third-party';terms=root/'terms'
    archives = read(licence/'source-archives.json')
    for name, checksum in {
        'pypdf-7.1.1.tar.gz': '2eff4e2fc5fb22a6d6711e6f1166cdc9ab5765d90cd0d77dfea3f4aa91a27b1d',
        'pypdfium2-5.15.2.tar.gz': '0185193bbdf0cc39f0bf31954c25f12edb81048bcb628ea4fc3dccf8d2ce2aef',
    }.items():
        target = licence/'sources'/name
        cp(pdf_sources/name, target, checksum)
        archives.append({'file':'sources/'+name,'sha256':checksum,'bytes':target.stat().st_size})
    write(licence/'source-archives.json', archives)
    (licence/'README.md').write_text(
        f"# Library sources for IMUlyzer 1.0.0\n\nThe outgoing inventory lists {len(archives)} archives "
        "in [source-archives.json](source-archives.json). See the [offline license center](../../licenses/INDEX.html) "
        "for component notices. Earlier profile verification records describe the build inputs.\n",encoding='utf-8')

    termspec=[('Overview',APP/'docs/GPU_RECIPIENT_TERMS.md','GPU_RECIPIENT_TERMS.md'),('Open-source rights',APP/'docs/GPU_LIBRARY_REPLACEMENT.md','LIBRARY_REPLACEMENT.md')]
    for title,pattern in [('NVIDIA CUDA','native-notices/cuda_cudart/*LICENSE*'),('NVIDIA cuDNN','native-notices/cudnn/*LICENSE*'),('Intel','native-notices/intel-openmp/*LICENSE*')]:
        matches=list(licence.glob(pattern));assert len(matches)==1,(title,matches)
        termspec.append((title,matches[0],'vendor/'+title.replace(' ','-')+'.txt'))
    documents=[]
    for title,src,name in termspec:
        cp(src,terms/name);documents.append({'title':title,'path':'terms/'+name,'sha256':sha(terms/name)})
    for row in documents:
        row['encoding'] = 'windows-1252' if row['title'] == 'Intel' else 'utf-8'
    write(terms/'recipient-terms.json',{'schema':1,'documents':documents})
    tree(licence/'terms',terms/'retained-component-terms')
    for n in ('LICENSE','NOTICE','LICENSE_SCOPE.md'):cp(APP/n,root/n)
    for n in ('USER_GUIDE.md','GPU_RUNTIME_TERMS.md','MESA_LLVM_NOTICES.txt'):cp(APP/'docs'/n,root/'docs'/n)
    from release_license_catalog import build_catalog
    compact_notice_mirror(root)
    build_catalog(root, portable=True)
    cp(APP/'scripts/FullPackageLauncher.cs',root/'launcher-source/FullPackageLauncher.cs')
    compiler=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    subprocess.run([str(compiler),'/nologo','/target:winexe','/reference:System.Windows.Forms.dll','/reference:System.Drawing.dll','/reference:System.Web.Extensions.dll','/out:'+str(root/'IMUlyzer.exe'),str(root/'launcher-source/FullPackageLauncher.cs')],check=True)
    from export_public_source import export
    policy=APP/'release/public-source-allowlist.json'
    cp(policy,evidence/'assembly-source-allowlist.json')
    export(APP,root/'source/editable-app',policy)
    with zipfile.ZipFile(root/'source/IMUlyzer-1.0.0-source.zip','x',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        for p in sorted((root/'source/editable-app').rglob('*')):
            if p.is_file():z.write(p,p.relative_to(root/'source/editable-app').as_posix())
    cp(APP/'release/PORTABLE_README.md',root/'README.md')
    write(root/'ASSEMBLY_STATUS.json',{'status':'assembled; verification pending','publication_authorized':False})
    write(evidence/'integrated.json',{'root':str(root),'bundle':str(bundle),'launcher_sha256':sha(root/'IMUlyzer.exe'),'source_manifest_sha256':sha(root/'source/editable-app/SOURCE_MANIFEST.json')})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','finish']);p.add_argument('--output',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--inventory',type=Path);p.add_argument('--build-envs',type=Path);p.add_argument('--bundle',type=Path)
    p.add_argument('--pdf-sources',type=Path)
    p.add_argument('--approved-figures',type=Path);p.add_argument('--article-export',type=Path);p.add_argument('--parameter-results',type=Path);a=p.parse_args()
    if a.phase=='prepare':
        if not all((a.inventory,a.build_envs,a.approved_figures,a.article_export,a.parameter_results)):
            p.error('prepare requires --inventory, --build-envs, --approved-figures, --article-export and --parameter-results')
        prepare(a.output.resolve(),a.evidence.resolve(),a.inventory.resolve(),a.build_envs.resolve(),a.approved_figures,a.article_export,a.parameter_results)
    else:
        if not a.bundle or not a.pdf_sources:
            p.error('finish requires --bundle and --pdf-sources')
        finish(a.output.resolve(),a.evidence.resolve(),a.bundle.resolve(),a.pdf_sources.resolve())
