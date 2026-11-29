"""Append-only UI checks in a synthetic offscreen session, not the live app."""
from copy import deepcopy
import numpy as np
from test_video_tapnext_workflow import tapnext_tab as _tapnext_tab
from test_video_tracking_histories import install
from test_video_plausibility import prediction

from cervical_imu_lab.ui.video_plausibility import check_saved, configuration
from cervical_imu_lab.ui.video_prediction_review import frame_review
from cervical_imu_lab.ui.session_video import capture_video, restore_video
from cervical_imu_lab.video.plausibility import FIELD, PlausibilityConfig
from cervical_imu_lab.ui import video_tracking_history as history

tapnext_tab = _tapnext_tab


def test_check_saved_adds_revision_and_yellow_navigation_without_inference(tapnext_tab, monkeypatch):
    tab,_=tapnext_tab
    original=install(tab,prediction(lambda ep:ep.__setitem__((3,0,1,0),180)),"forward_only")
    before=original.endpoints_xy.copy()
    corrections=deepcopy(tab._corrections)
    launches=[]
    monkeypatch.setattr(tab._pool,'start',launches.append)
    tab.check_predictions_button.click()
    checked=tab._tracking_result
    assert checked is not original
    assert checked.metadata[FIELD]['rejected_count']==1
    assert history.is_current(tab,checked)
    rows=tab._tapnext_mode_history['forward_only']
    assert original in rows and checked is rows[-1]
    np.testing.assert_array_equal(original.endpoints_xy,before)
    assert tab._corrections==corrections and not launches
    review=frame_review(tab,checked,3)
    assert review['S1']['status']==['yellow','yellow']
    assert 'stretched' in review['S1']['tooltip']
    selected=[]
    monkeypatch.setattr(tab,'show_frame',selected.append)
    tab._frame_index=2
    tab.next_review_button.click()
    assert selected==[3]
    check_saved(tab)
    assert tab._tracking_result is checked and len(rows)==2


def test_settings_and_checked_evidence_survive_session_and_setup_roundtrip(tapnext_tab,tmp_path):
    tab,_=tapnext_tab
    install(tab,prediction(lambda ep:ep.__setitem__((3,0,1,0),180)),"forward_only")
    tab._plausibility_configuration=PlausibilityConfig(maximum_length_ratio=2.5).payload()
    check_saved(tab)
    revision=tab._tracking_result.metadata['tracking_revision']['id']
    setup=tab.save_session(tmp_path/'setup.videosetup.json')
    payload=capture_video(tab,tmp_path/'session')
    tab._plausibility_configuration=None
    tab.load_session(setup)
    assert configuration(tab)['maximum_length_ratio']==2.5
    assert not restore_video(tab,payload,tmp_path/'session')
    assert tab._tracking_result.metadata['tracking_revision']['id']==revision
    assert not tab._tracking_result.valid[3,0]
    assert FIELD in tab._tracking_result.metadata


def test_active_worker_blocks_saved_check_without_mutation(tapnext_tab):
    tab,_=tapnext_tab
    original=tab._tracking_result
    tab._active_worker=object()
    try:
        check_saved(tab)
        assert tab._tracking_result is original
    finally:
        tab._active_worker=None


def test_baseline_checked_view_is_cached_per_immutable_revision(tapnext_tab, monkeypatch):
    tab,_=tapnext_tab
    install(tab,prediction(),"forward_only")
    calls=[]
    monkeypatch.setattr(tab,'_tapnext_baseline_selected',lambda:True)
    def baseline(result):
        calls.append(result)
        return result
    monkeypatch.setattr('cervical_imu_lab.video.backends.tapnext.tapnext_baseline_view',baseline)
    assert tab._analysis_tracking_result() is tab._tracking_result
    assert tab._analysis_tracking_result() is tab._tracking_result
    assert len(calls)==1
    tab._tracking_result=prediction()
    assert tab._analysis_tracking_result() is tab._tracking_result
    assert len(calls)==2


def test_neural_worker_checks_source_pixel_predictions_automatically(qtbot, monkeypatch, tmp_path):
    from dataclasses import replace
    from threading import Event
    from test_video_tapnext_workflow import _Reader, _result
    from cervical_imu_lab.ui.video_workbench import _TrackingWorker
    from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
    from cervical_imu_lab.video.preprocessing import PreprocessingConfig, PreprocessingProfile

    source=_Reader()
    source.assert_source_unchanged=lambda **kwargs:None
    source.close=lambda:None
    monkeypatch.setattr('cervical_imu_lab.video.io.VideoReader',lambda path:source)
    class Tracker:
        def track(self,frames,edges,profile,**kwargs):
            endpoints=np.repeat(np.asarray(edges[0].endpoints_xy)[None,None],2,axis=0)
            endpoints[1,0,1,1]+=12  # Three times the reviewed edge length.
            return replace(_result(profile,endpoints),backend_id='tapnext')
    monkeypatch.setattr('cervical_imu_lab.video.backends.registry.get_backend',lambda *a,**k:Tracker())
    worker=_TrackingWorker(
        path=tmp_path/'synthetic.MOV',edges=(HolderEdge('S1',(4,3),(4,7),frame_index=0),),
        profile=HolderGeometryProfile('holder',10.0,sensor_ids=('S1',)),
        backend_id='tapnext',start_frame=0,stop_frame=1,cancel_event=Event(),
        preprocessing_config=PreprocessingConfig.preset(PreprocessingProfile.LEARNED_RGB_IDENTITY,
            roi_upright_xywh=(2,1,10,8),output_size_wh=(20,16)),
        use_prepared_cache=False,processing_mode='native')
    results,failures=[],[]
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message,trace:failures.append((message,trace)))
    worker.run()
    assert not failures,failures
    assert len(results)==1
    checked=results[0]
    assert checked.valid[0,0] and not checked.valid[1,0]
    assert checked.metadata[FIELD]['coordinate_space']=='upright_source_video_pixels'
    assert checked.metadata[FIELD]['rejected_count']==1
