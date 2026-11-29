"""No model/runtime required: masks, scientific evidence and downstream contracts."""
from dataclasses import replace
import json

import numpy as np
import pytest

from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.plausibility import (
    FIELD, PlausibilityConfig, apply_plausibility, original_view,
)
from cervical_imu_lab.video.draft_predictions import review_evidence


def prediction(edit=None, *, fps=30, frames=None, manual=(0,), missing=()):
    n=12
    ep=np.zeros((n,8,2,2),float)
    ep[:,:,:,0]=np.arange(8)[None,:,None]*15+40
    ep[:,:,0,1]=60
    ep[:,:,1,1]=50
    if edit:
        edit(ep)
    valid=np.ones((n,8),bool)
    for row,h in missing:
        valid[row,h]=False
    raw=ep.copy()
    ep[~valid]=np.nan
    sources=np.full((n,8),'tapnext_prediction',dtype='U64')
    sources[~valid]='missing'
    for row in manual:
        sources[row,valid[row]]='investigator_reviewed_correction_keyframe'
    return TrackingResult(
        backend_id='tapnext',sensor_ids=tuple('S'+str(i+1) for i in range(8)),
        frame_indices=np.arange(n) if frames is None else frames,timestamps_s=np.arange(n)/fps,
        endpoints_xy=ep,centers_xy=ep.mean(axis=2),
        orientation_rad=np.arctan2(ep[:,:,1,1]-ep[:,:,0,1],ep[:,:,1,0]-ep[:,:,0,0]),
        valid=valid,confidence=np.ones((n,8)),endpoint_observed=np.zeros((n,8,2),bool),
        observation_source=sources,
        profile=HolderGeometryProfile('test',edge_height_mm=10,center_offset_normal_mm=0,center_offset_parallel_mm=0),
        metadata={'review_image_size_wh':[256,256],
                  'raw_model_tracks_upright_xy':raw.reshape(n,16,2),
                  'model_point_visibility':np.ones((n,16),bool),
                  'model_point_confidence':np.ones((n,16)),
                  'tracking_revision':{'id':'original','mode':'forward_only',
                                       'inputs':{'mode':'forward_only'}}})


@pytest.mark.parametrize('changes',[
    {'minimum_length_ratio':1}, {'maximum_length_ratio':.5}, {'maximum_rotation_deg':180},
    {'maximum_endpoint_step_px':float('nan')}, {'maximum_relative_step_px':0},
])
def test_configuration_rejects_invalid_thresholds(changes):
    with pytest.raises(ValueError):
        PlausibilityConfig(**changes)


def test_stretch_collapse_and_reversal_are_flagged_without_mutating_evidence():
    def edit(ep):
        ep[3,0,1,0]+=100
        ep[5,1,1]=ep[5,1,0]+[1,0]
        ep[7:10,2]=ep[7:10,2,::-1,:]
    raw=prediction(edit)
    frozen=raw.endpoints_xy.copy()
    checked=apply_plausibility(raw)
    assert not checked.valid[3,0] and not checked.valid[5,1]
    assert not checked.valid[7:10,2].any()
    assert checked.valid[10,2]
    np.testing.assert_array_equal(raw.endpoints_xy,frozen)
    np.testing.assert_array_equal(original_view(checked).endpoints_xy,raw.endpoints_xy)
    np.testing.assert_array_equal(checked.confidence,raw.confidence)
    assert np.isnan(checked.endpoints_xy[3,0]).all()
    assert checked.observation_source[3,0]=='missing'
    assert np.all(~checked.endpoint_observed[~checked.valid])
    assert apply_plausibility(checked) is checked
    assert np.all(checked.valid[:,3:])


def test_displaced_plateau_remains_rejected_until_recovery_or_manual_reference():
    def edit(ep):ep[3:9,0]+= [30,0]
    raw=prediction(edit)
    checked=apply_plausibility(raw)
    assert not checked.valid[3:9,0].any()
    assert checked.valid[9:,0].all()
    reviewed=apply_plausibility(prediction(edit,manual=(0,6)))
    assert not reviewed.valid[3:6,0].any()
    assert reviewed.valid[6:9,0].all()
    np.testing.assert_array_equal(reviewed.endpoints_xy[6],raw.endpoints_xy[6])


def test_common_fast_translation_and_rotation_are_not_individual_outliers():
    def edit(ep):
        for i in range(len(ep)):
            theta=np.deg2rad(55*i)
            rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            # Rotate edges about their centres, sharing the same translation.
            mid=ep[i].mean(axis=1)
            ep[i]=(ep[i]-mid[:,None])@rotation.T+mid[:,None]+[20*i,0]
    assert apply_plausibility(prediction(edit)).valid.all()


def test_native_missingness_and_frame_gaps_are_not_interpolated_or_compared():
    def edit(ep):ep[4:,0]+=[30,0]
    checked=apply_plausibility(prediction(edit,missing=((3,0),)))
    assert not checked.valid[3,0] and checked.valid[4,0]
    frames=np.arange(12);frames[4:]+=3
    checked=apply_plausibility(prediction(edit,frames=frames))
    assert checked.valid.all()


def test_thresholds_scale_with_native_time_and_rechecking_uses_original():
    def edit(ep):ep[3,0]+=[15,0]
    assert not apply_plausibility(prediction(edit)).valid[3,0]
    assert apply_plausibility(prediction(edit,fps=15)).valid[3,0]
    raw=prediction(edit); checked=apply_plausibility(raw)
    loose=apply_plausibility(checked,PlausibilityConfig(maximum_endpoint_step_px=50,maximum_relative_step_px=50))
    assert loose.valid.all()
    np.testing.assert_array_equal(original_view(loose).endpoints_xy,raw.endpoints_xy)


def test_flags_are_reviewable_but_cannot_enter_draft_calculations_and_roundtrip():
    from cervical_imu_lab.video.measurement_dataset import dataset_from_tracking,tracking_from_dataset,with_draft_predictions
    from cervical_imu_lab.video.trial_alignment import timeline_identity,tracked_pose_at_times

    raw=prediction(lambda ep:ep.__setitem__((3,0,1,0),180))
    checked=apply_plausibility(raw)
    review=review_evidence(checked,(256,256))
    assert list(review['status'][3,0])==['yellow','yellow']
    assert 'stretched' in review['reason'][3,0]
    assert review['needs_review'][3] and not review['draft_inclusion_mask'][3,0]
    np.testing.assert_array_equal(review['selected_endpoints_xy'][3,0],raw.endpoints_xy[3,0])
    data=dataset_from_tracking(checked,{'sha256':'a'*64,'timeline':timeline_identity(raw.timestamps_s)},
        initial_geometry={'metadata':{'reference_frame':0,'reference_timestamp_s':0.,'source_video_sha256':'a'*64}})
    draft=with_draft_predictions(data,enabled=True)
    loaded=tracking_from_dataset(json.loads(json.dumps(draft,allow_nan=False)))
    assert not loaded.valid[3,0]
    assert not tracked_pose_at_times(loaded,[raw.timestamps_s[3]]).valid[0,0]
    assert not tracked_pose_at_times(loaded,[(raw.timestamps_s[2]+raw.timestamps_s[3])/2]).valid[0,0]
    np.testing.assert_array_equal(original_view(loaded).endpoints_xy,raw.endpoints_xy)


def test_checked_revision_has_distinct_identity_and_preserves_parent_inputs():
    from cervical_imu_lab.ui.video_plausibility import checked_revision
    raw=prediction(lambda ep:ep.__setitem__((3,0,1,0),180))
    changed=checked_revision(raw,PlausibilityConfig().payload())
    old=raw.metadata['tracking_revision'];new=changed.metadata['tracking_revision']
    assert old['id']=='original' and new['id']!=old['id']
    assert new['parent_revision_id']=='original'
    assert 'plausibility_configuration' not in old['inputs']
    assert new['inputs']['plausibility_configuration']==PlausibilityConfig().payload()
    assert checked_revision(changed,PlausibilityConfig().payload()) is changed


def test_baseline_view_checks_its_own_evidence_not_corrected_mask():
    from cervical_imu_lab.video.backends.tapnext_corrections import tapnext_baseline_view,BASELINE_FIELDS
    raw=prediction(lambda ep:ep.__setitem__((3,0,1,0),180))
    clean=prediction()
    raw=replace(raw,metadata={**raw.metadata,'tapnext_baseline_result':{k:getattr(clean,k) for k in BASELINE_FIELDS}})
    checked=apply_plausibility(raw)
    assert not checked.valid[3,0]
    baseline=tapnext_baseline_view(checked)
    assert baseline.valid.all()
    assert baseline.metadata[FIELD]['rejected_count']==0
