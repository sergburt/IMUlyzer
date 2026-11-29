"""Verify an assembled candidate; no inference, saves, or publication implied."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
from prepare_full_package import release_inputs, ARTWORK_POLICY, check_tiffs, parameter_selection, read, sha, write, owned, SID, relocate_locators, retained_directories

def verify(root, evidence, inventory, seal=False, deep=False, runtime_evidence=None):
    evidence.mkdir(parents=True, exist_ok=True)
    errors=[];checks={}
    def check(condition, message):
        if not condition: errors.append(message)
    # Test actual application persistence APIs against the staged library only.
    from cervical_imu_lab.persistence.session_store import SessionStore
    from cervical_imu_lab.services.timing_sensitivity import validate_state
    from cervical_imu_lab.video.backends.neural_protocol import load_runtime_manifest, with_model_input_resolution
    store=SessionStore(root/'Sessions Library')
    payload,snapshot,record=store.load_snapshot(SID)
    expected=read(inventory/'full-package-plan.json')['session']
    check(record['revision']==expected['revision'],'Wrong session revision')
    history=read(snapshot/'workspace/history.json');run=expected['runs'][0]
    check([r['run_id'] for r in history['runs']]==[run],'Wrong RUN')
    check(payload['video']['imu_selection']['run_id']==run,'Video selector points to another RUN')
    validate_state(payload['domain']['timing_sensitivity'])
    timing=payload['domain']['timing_sensitivity']['results'][0]
    check(timing['run_id']==run and len(timing['trials'])==22,'Timing provenance/count')
    with zipfile.ZipFile(snapshot/payload['comparisons'][0]['artifact']) as z:
        check(z.testzip() is None,'Methods CRC')
        h=json.loads(z.read('header.json'))
        check(h['state']=='complete' and h['record_count']==616 and run in json.dumps(h['manifest']['parent_run']),'Methods identity/count')
    idx=read(snapshot/'analysis/generated/index.json')
    check(len(idx['records'])==37 and all(r['analysis']['source_run_id']==run for r in idx['records']),'Analysis source/count')
    checks.update(session_revision=record['revision'],run=run,methods_records=h['record_count'],timing_trials=len(timing['trials']),timing_identity=timing['result_sha256'],standard_figures=len(idx['records']))
    for r in read(root/'study/INPUT_MANIFEST.json')['files']:
        check(sha(owned(root,r['destination_relative']))==r['sha256'],'Input hash: '+r['destination_relative'])
    checks['inputs']=len(read(root/'study/INPUT_MANIFEST.json')['files'])
    from cervical_imu_lab.video.io import discover_corpus_videos
    expected_videos = {f'E{i}':root/'measurments/video/Public'/f'E{i}.MOV' for i in (1,2,3)}
    check(discover_corpus_videos(root)==expected_videos,'Fresh workspace MOV selection')
    from cervical_imu_lab.video.trial_alignment import resolve_segment_paths, draft_segment
    from csv import DictReader
    import math
    processing = resolve_segment_paths(payload['settings']['_processing_video_segments'], root)
    starts = {}
    for trial in processing['segments']:
        path, start, bounds = draft_segment(processing, trial)
        check('start_s' in bounds and Path(path) == expected_videos[trial.split('_')[0]],
              'Unresolved saved Processing segment: '+trial)
        starts[trial] = start
    check(len(starts)==22, 'Processing segment count')
    checks['processing_segment_starts_s'] = starts
    proxy_sources = {v['video_id']:v for v in read(root/'app/config/trials.json')['videos']}
    checks['original_mp4_proxy_samples'] = {}
    for series, movie in expected_videos.items():
        record = proxy_sources[series]
        proxy = record['pose_landmarks']
        curve = owned(root, proxy['path'])
        check(proxy['mapped_raw_video_id']==series and sha(movie)==record['source']['sha256'], 'Processing proxy identity: '+series)
        with curve.open(newline='', encoding='utf8') as file:
            rows = list(DictReader(file))
        detected = sum(math.isfinite(float(row['head_to_shoulder_deg'])) for row in rows)
        check(0 < detected == len(rows) == proxy['row_count'] and
              [int(row['frame_index']) for row in rows]==[i*proxy['sampled_frame_stride'] for i in range(len(rows))] and
              all(row['file']==proxy['file_alias_in_column'] for row in rows),
              'Processing proxy samples: '+series)
        checks['original_mp4_proxy_samples'][series] = detected
    check(not list((root/'measurments/video').rglob('*.mp4')), 'Legacy video unexpectedly packaged')
    check(read(root/'study/INPUT_MANIFEST.json')['files']==release_inputs(inventory),'Input inventory selection')
    # Mutable locators must resolve inside the package even while original files exist.
    locators=[]
    for v in [payload['video'],*[x['payload'] for x in payload['video']['retained_video_sources'].values()]]:
        p=owned(root,v['source_video']);check(sha(p)==v['source_video_sha256'],'Video locator identity');locators.append(str(p))
    for v in payload['domain']['trial_sources'].values():
        p=owned(root,v['path']);check(p.is_file(),'Trial locator missing')
    checks['video_locators']=locators
    from PIL import Image
    article=list((root/'results/Article').glob('*.tiff'));supp=list((root/'results/Article/Supplementary').glob('*.tiff'))
    policy=read(ARTWORK_POLICY)
    check_tiffs(root/'results/Article',{name:entry['sha256'] for name,entry in policy['main'].items()})
    check_tiffs(root/'results/Article/Supplementary',policy['supplementary'])
    article_manifest=root/'results/article-export-manifest.json'
    check(sha(article_manifest)==policy['article_manifest_sha256'],'Article export receipt')
    analysis_manifest = root/'results/analysis-export-manifest.json'
    check(sha(analysis_manifest)==policy['analysis_manifest_sha256'], 'Analysis export receipt')
    analysis_figures = read(analysis_manifest)['figures']
    for row in analysis_figures:
        folder = owned(root/'results', row['directory'])
        for name, checksum in row['sha256'].items():
            check(sha(owned(folder, name))==checksum, 'Analysis export: '+row['directory']+'/'+name)
    checks['article_analysis_components'] = len(analysis_figures)
    for entry in read(article_manifest)['figures']:
        for key in ('source','measurements'):
            if key in entry:
                check(sha(owned(root/'results',entry[key]))==entry[key+'_sha256'],'Article '+key)
    parameters=root/'article-parameter-results'/policy['run_sha256']
    for name,checksum in parameter_selection(parameters).items():
        check(sha(owned(parameters,name))==checksum,'Native parameter results: '+name)
    for p in article+supp:
        with Image.open(p) as im:
            dpi=im.info.get('dpi');check(im.mode=='RGB' and dpi and all(abs(x-300)<.1 for x in dpi) and abs(im.width/300*25.4-180)<.2,'TIFF format: '+p.name)
    checks.update(article_main=len(article),article_supplementary=len(supp))
    ex=read(root/'results/EXPORT_INDEX.json')
    for r in ex['files']:check(sha(owned(root,r['path']))==r['sha256'],'Export hash: '+r['path'])
    checks['export_files']=len(ex['files'])
    model_checks=[]
    for row in read(root/'neural/MODELS.json')['models']:
        m=load_runtime_manifest(row['backend_id'],root=root/'neural/runtimes')
        if row['registration_relative'].endswith('manifest-512.json'):m=with_model_input_resolution(m,512)
        for path in (m.python_executable,m.worker_script,m.repository_root,m.checkpoint_path):check(path.resolve().is_relative_to(root),'Runtime escapes package: '+str(path))
        check(sha(m.checkpoint_path)==row['checkpoint_sha256'],'Checkpoint hash: '+row['checkpoint_name'])
        model_checks.append({'backend':m.backend_id,'variant':m.model_variant,'resolution':m.model_options['resolution'],'sha256':row['checkpoint_sha256']})
    check(len(model_checks)==8,'Runtime count');checks['runtimes']=model_checks
    if runtime_evidence:
        execution = read(runtime_evidence)
        actual = execution['configurations']
        expected_runs = {(m['backend']+'-'+str(m['resolution']), m['sha256']) for m in model_checks}
        observed_runs = {(r['configuration'], r['checkpoint_sha256']) for r in actual}
        check(execution['passed'] and len(actual)==8 and observed_runs==expected_runs
              and all(r['exit_code']==0 and r['isolation_checked'] and r['output_shape']==[3,16,2]
                      for r in actual), 'Tracking execution evidence differs from shipped configurations')
        checks['synthetic_tracking_configurations_passed'] = len(actual)
    # Binary study bundles remain exact, including frozen provenance paths.
    old_rows=read(inventory/'session-files.json');changed=[]
    input_rows=release_inputs(inventory)
    repo=Path(__file__).resolve().parents[2]
    locator_map={str((repo/r['source_relative']).resolve()).replace('\\','/').casefold():r['destination_relative'] for r in input_rows}
    allowed={'payload.json','manifest.json',*[p.relative_to(snapshot).as_posix() for p in snapshot.rglob('video_annotation.json')]}
    compact = retained_directories(payload)
    for r in old_rows:
        name = r["path"]
        for old, new in compact.items():
            if name.startswith(old + "/"):
                name = new + name[len(old):]
                break
        if sha(owned(snapshot,name))!=r['sha256']:
            changed.append(r['path']);check(name in allowed,'Unexpected changed result: '+name)
        check(sha(Path(r['source']))==r['sha256'],'Original result changed: '+r['path'])
        if name in allowed and name!='manifest.json':
            expected_json=read(Path(r['source']))
            relocate_locators(expected_json,locator_map,annotation=Path(r['path']).name=='video_annotation.json')
            if name == "payload.json":
                for old, new in compact.items():
                    record = expected_json["video"]["retained_video_sources"][old.split("/")[1]]
                    check(record["directory"] == old, "Original video directory mismatch")
                    record["directory"] = new
            check(read(owned(snapshot,name))==expected_json,'Unexpected semantic change: '+r['path'])
    checks['changed_package_locator_files']=changed;checks['original_snapshot_files_verified']=len(old_rows)
    for r in release_inputs(inventory):
        original=Path(__file__).resolve().parents[2]/r['source_relative']
        check(sha(original)==r['sha256'],'Original input changed')
    with zipfile.ZipFile(root/'study/Public-reference.imusession.zip') as z:
        check(z.testzip() is None,'Reference archive CRC')
        for name in z.namelist():
            if name.endswith('/'):continue
            check(z.read(name)==(snapshot.parent.parent/name).read_bytes(),'Reference archive mismatch '+name)
    if deep:
        from cervical_imu_lab.persistence.session_history import deep_verify_saved_history
        from cervical_imu_lab.persistence.video_history import load_video_history
        from cervical_imu_lab.ui.session_bindings import preflight_workspace
        from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
        from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
        check(deep_verify_saved_history(snapshot/'workspace/history.json')==1,'RUN deep check')
        preflight_workspace(payload,snapshot);gc.collect()
        videos=[]
        for f in snapshot.rglob('video_tracking_history.json'):
            graph=load_video_history(f);cat=graph['_history_catalogue'];cat.verify_files()
            for entry in graph['tapnext_revisions']:cat.resolve(entry.identity)
            videos.append(f.relative_to(snapshot).as_posix());del graph,cat;gc.collect()
        registry=SharedVideoRegistry();registry.restore(load_shared_measurements(snapshot/'shared_video_measurements.zip'))
        check(len(registry.datasets)==3 and len(registry.runs)==1 and len(next(iter(registry.runs.values())))==22,'Shared registry bindings')
        checks.update(deep_run_identity=True,workspace_preflight=True,tracking_histories=videos,shared_datasets=3,shared_trial_bindings=22)
    source=root/'source/editable-app';sm=read(source/'SOURCE_MANIFEST.json')
    for r in sm['files']:check(sha(owned(source,r['path']))==r['sha256'],'Source mismatch '+r['path'])
    for profile in ('torch','jax'):
        pr=root/'neural/profiles'/profile;meta=read(pr/'PROFILE.json')
        for name in meta['worker_files']:check(sha(pr/'worker_source'/name)==sha(source/'src'/name),'Worker/source mismatch '+name)
    checks['editable_source_files']=len(sm['files'])
    from PyInstaller.archive.readers import CArchiveReader
    archive=CArchiveReader(str(root/'app/CervicalIMULab.exe'))
    pyz=archive.open_embedded_archive('PYZ.pyz');parity=[]
    for name in pyz.toc:
        if name=='cervical_imu_lab' or name.startswith('cervical_imu_lab.'):
            path=source/'src'/Path(*name.split('.'))
            path=path/'__init__.py' if path.is_dir() else path.with_suffix('.py')
            code=pyz.extract(name)
            check(compile(path.read_bytes(),code.co_filename,'exec',dont_inherit=True)==code,'Frozen/source mismatch '+name)
            parity.append(name)
    check(bool(parity),'No frozen application modules checked')
    checks['frozen_source_modules']=len(parity)
    # Each copied source archive has independently recorded expected bytes.
    lic=root/'source/third-party'
    for r in read(lic/'source-archives.json'):check(sha(owned(lic,r['file']))==r['sha256'],'Component source archive '+r['file'])
    checks['component_source_archives']=len(read(lic/'source-archives.json'))
    result={'status':'PASS' if not errors else 'FAIL','checks':checks,'errors':errors,'results_recalculated':False,'clean_windows_test':False,'release_cleared':False}
    write(evidence/'verification.json',result)
    if errors:raise ValueError(errors)
    if seal:
        if runtime_evidence:
            models = read(root/'neural/MODELS.json')
            models.update(new_inference_qualification=True, qualification_scope='Synthetic inference on build host',
                          execution_evidence='TRACKING_VERIFICATION.json')
            write(root/'neural/MODELS.json', models)
            write(root/'neural/TRACKING_VERIFICATION.json', execution)
        write(root/'ASSEMBLY_STATUS.json',{'status':'local build verified','deep_public_check':deep,
              'executed_tracking_configurations':checks.get('synthetic_tracking_configurations_passed',0),
              'publication_authorized':False,'clean_windows_qualified':False})
        rows=[]
        for p in sorted(root.rglob('*')):
            if p.is_symlink() or p.is_junction():raise ValueError('Package link: '+str(p))
            if p.is_file() and p not in {root/'RELEASE_MANIFEST.json',root/'SHA256SUMS.txt'}:
                rows.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
        write(root/'RELEASE_MANIFEST.json',{'schema':1,'version':'1.0.0','platform':'Windows x64','status':'local portable build','publication_authorized':False,'files':rows})
        (root/'SHA256SUMS.txt').write_text(''.join(r['sha256']+'  '+r['path']+'\n' for r in rows),encoding='utf-8')
        write(evidence/'sealed.json',{'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'manifest_sha256':sha(root/'RELEASE_MANIFEST.json')})
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--seal',action='store_true');p.add_argument('--deep',action='store_true');p.add_argument('--runtime-evidence',type=Path);a=p.parse_args()
    verify(a.root.resolve(),a.evidence.resolve(),a.inventory.resolve(),a.seal,a.deep,a.runtime_evidence)
