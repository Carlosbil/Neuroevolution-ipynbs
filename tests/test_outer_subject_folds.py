"""External rotation must exclude each held-out person and all their variants."""

import numpy as np
from pathlib import Path
import pandas as pd
import pytest

from neuroevolution import config as config_module
from neuroevolution.config import get_default_config, validate_config
from neuroevolution.evolution.engine import HybridNeuroevolution
from tests.test_evolution_resume import saved_evolution
from scripts.prepare_outer_folds import make_outer_people, assign_outer_rows, export_protocol
from scripts.prepare_outer_folds import resolve_source_root, recording_pool, SOURCE_FOLDERS
from tests.test_old_vowels_dataset import reference_people, source_rows


def test_external_rotation_preserves_first_test_and_covers_every_person_once():
    reference = reference_people()
    folds = make_outer_people(reference)
    assert set(folds[0].loc[folds[0].split.eq('test'), 'person_id']) == set(
        reference.loc[reference.split.eq('test'), 'person_id'])
    assert set(reference.loc[reference.split.eq('val'), 'person_id']) <= set(
        folds[0].loc[folds[0].split.eq('val'), 'person_id'])
    seen = set()
    for people in folds:
        test = set(people.loc[people.split.eq('test'), 'person_id'])
        assert seen.isdisjoint(test)
        seen.update(test)
        assert people.groupby('split').size().to_dict() == {'train': 60, 'val': 20, 'test': 20}
        assert people.loc[people.split.eq('train')].groupby(['cv_fold', 'label']).size().eq(6).all()
    assert seen == set(reference.person_id)
    for first, second in zip(folds, make_outer_people(folds[0])):
        pd.testing.assert_frame_equal(first, second)


def test_all_real_and_generated_recordings_follow_their_person_in_every_rotation():
    reference = reference_people()
    source = source_rows(reference)
    for people in make_outer_people(reference):
        rows, excluded = assign_outer_rows(source, people)
        held_out = set(people.loc[people.split.eq('test'), 'person_id'])
        assert rows.loc[rows.split.eq('test'), 'origin'].eq('real').all()
        assert set(excluded.person_id) == held_out
        assert excluded.origin.eq('generated').all()
        assert rows.groupby('person_id').split.nunique().eq(1).all()
        for fold in range(5):
            inner = rows.loc[rows.split.eq('train')]
            train = inner.loc[inner.cv_fold.ne(fold)]
            val = inner.loc[inner.cv_fold.eq(fold)]
            assert train.person_id.nunique() == 48 and val.person_id.nunique() == 12
            assert set(train.person_id).isdisjoint(val.person_id)
            assert (set(train.person_id) | set(val.person_id)).isdisjoint(held_out)
            assert set(train.source_audio_id).isdisjoint(val.source_audio_id)


def test_exported_arrays_match_person_manifest_for_both_representations(tmp_path):
    reference = reference_people()
    pool = source_rows(reference)
    for index in pool.index:
        for column, offset in [('audio_npy_path', 0), ('image_npy_path', 10000)]:
            path = tmp_path / f'{column}_{index}.npy'
            np.save(path, np.full((1, 2), index + offset, dtype=np.float32))
            pool.loc[index, column] = str(path)
    people = make_outer_people(reference)[2]
    rows, excluded = assign_outer_rows(pool, people)
    target = tmp_path / 'fold_3'
    export_protocol(rows, people, excluded, target, 'demo')
    for directory, offset in [('arrays_audio', 0), ('arrays', 10000)]:
        for split in ['train', 'val', 'test']:
            csv = pd.read_csv(target / f'{split}.csv')
            x = np.load(target / directory / f'X_{split}_demo.npy')
            y = np.load(target / directory / f'y_{split}_demo.npy')
            for index, record in enumerate(csv.itertuples()):
                original_index = pool.index[pool.source_path.eq(record.source_path)][0]
                assert np.all(x[index] == original_index + offset)
            assert y.tolist() == csv.label_binary.tolist()


def test_config_selects_external_data_and_isolates_resume_artifacts(monkeypatch):
    paths, outputs = set(), set()
    for fold in range(1, 6):
        monkeypatch.setattr(config_module, 'DEFAULT_OUTER_FOLD', fold)
        config = get_default_config()
        validate_config(config)
        assert config['outer_fold'] == fold
        assert config['data_path'].replace('\\', '/').endswith(f'/outer_folds/fold_{fold}')
        assert config['num_folds'] == 5
        paths.add(config['data_path'])
        outputs.add(config['artifacts_dir'])
    assert len(paths) == len(outputs) == 5


@pytest.mark.parametrize('fold', [0, 6, True, 1.5, '2'])
def test_invalid_external_fold_is_rejected(fold):
    config = get_default_config()
    config['outer_fold'] = fold
    with pytest.raises(ValueError, match='outer_fold'):
        validate_config(config)


@pytest.mark.parametrize('change', ['outer_fold', 'data_split_protocol'])
def test_resume_cannot_reuse_fitness_from_another_subject_protocol(tmp_path, change):
    import torch
    _, config = saved_evolution(tmp_path)
    config[change] = 2 if change == 'outer_fold' else 'historical_70_10_20'
    resumed = HybridNeuroevolution(config, torch.device('cpu'))
    with pytest.raises(ValueError, match=change):
        resumed.initialize_population()


def test_vps_source_path_is_relocated_under_artifacts(tmp_path):
    root = tmp_path / 'artifacts' / 'old_vowels_dataset'
    source = root.parent / 'old_data_do_not_use'
    for folder in SOURCE_FOLDERS:
        (source / folder).mkdir(parents=True)
    assert resolve_source_root(root, 'G:\\previous\\old_data_do_not_use') == source.resolve()


def test_vps_can_recover_synthetic_pool_from_cached_arrays_without_original_wavs(tmp_path):
    import json
    root = tmp_path / 'artifacts' / 'old_vowels_dataset'
    root.mkdir(parents=True)
    records = source_rows(reference_people()).iloc[:3].copy()
    records.iloc[:1].to_csv(root / 'manifest.csv', index=False)
    excluded = records.iloc[1:]
    excluded.to_csv(root / 'excluded_test_generated.csv', index=False)
    (root / 'dataset_config.json').write_text(json.dumps({'source_root': 'G:/unavailable/old_data_do_not_use'}))
    for record in excluded.itertuples():
        for directory in ('audio', 'spectrogram'):
            path = root / 'outer_folds' / 'recordings' / directory / (Path(record.source_path).stem + '.npy')
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.ones((1, 2), dtype=np.float32))
    pool = recording_pool(root)
    assert len(pool) == 3
    assert pool.loc[pool.origin.eq('generated'), 'audio_npy_path'].map(lambda path: Path(path).is_file()).all()
