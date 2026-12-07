"""Generate five subject-disjoint 60/20/20 protocols from prepared recordings.

Run after dataset preparation: python -m scripts.prepare_outer_folds
The original people.csv is the immutable reference for external fold 1's test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import wave

import numpy as np
import pandas as pd

from scripts.prepare_old_vowels_dataset import (
    N_FOLDS, SOURCE_FOLDERS, log_mel, mel_filters, partition_rows, require, validate_groups,
)


def resolve_source_root(root: Path, configured: str | None = None) -> Path:
    """Prefer the relocated VPS files over an absolute path from another host."""
    basename = str(configured or 'old_data_do_not_use').replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]
    candidates = [root.parent / basename, root.parent / 'old_data_do_not_use',
                  root.parent.parent / basename, root.parent.parent / 'old_data_do_not_use', root]
    if configured:
        candidates.append(Path(configured))
    for candidate in candidates:
        if all((candidate / folder).is_dir() for folder in SOURCE_FOLDERS):
            return candidate.resolve()
    raise FileNotFoundError(
        f'Original WAV folders not found near {root}. Upload '
        f'{root / "outer_folds" / "recordings"} from the prepared local dataset, '
        'or put the four original audio folders in ./artifacts/old_data_do_not_use '
        'and pass --source-root if needed. No Windows JSON path needs editing.')


def make_outer_people(reference: pd.DataFrame, seed: int = 42) -> list[pd.DataFrame]:
    """Preserve the historical test, then cover every remaining subject once."""
    columns = ['person_id', 'label', 'label_binary', 'split', 'cv_fold']
    reference = reference[columns].copy().sort_values('person_id').reset_index(drop=True)
    require(len(reference) == 100 and reference.person_id.nunique() == 100,
            'Expected 100 unique reference people')
    require(reference.groupby('label').size().to_dict() == {'Control': 50, 'Patologicas': 50},
            'Expected 50 people per class')
    buckets = [set() for _ in range(5)]
    for _, group in reference.groupby('label', sort=True):
        class_seed = seed + int(group.iloc[0].label_binary)
        rng = np.random.default_rng(class_seed)
        held_out = group.loc[group.split.eq('test'), 'person_id'].tolist()
        require(len(held_out) == 10, 'Historical test must contain 10 people per class')
        buckets[0].update(held_out)
        # Historical validation stays in validation for external fold 1.
        # Complete it deterministically with five former training people.
        val = group.loc[group.split.eq('val'), 'person_id'].tolist()
        require(len(val) in (5, 10), 'Expected 5 or 10 reference validation people per class')
        train = rng.permutation(group.loc[group.split.eq('train'), 'person_id']).tolist()
        val += train[:10 - len(val)]
        buckets[1].update(val)
        remaining = np.random.default_rng(class_seed + 100).permutation(
            sorted(set(group.person_id) - set(held_out) - set(val)))
        for offset in range(3):
            buckets[offset + 2].update(remaining[offset * 10:(offset + 1) * 10])
    require(len(set.union(*buckets)) == 100 and sum(map(len, buckets)) == 100,
            'External test groups must cover every person exactly once')
    result = []
    for outer in range(5):
        people = reference.copy()
        people['split'] = 'train'
        people.loc[people.person_id.isin(buckets[(outer + 1) % 5]), 'split'] = 'val'
        people.loc[people.person_id.isin(buckets[outer]), 'split'] = 'test'
        people['cv_fold'] = pd.Series(pd.NA, index=people.index, dtype='Int64')
        # 60 training people -> five internal folds, six subjects/class/fold.
        inner_rng = np.random.default_rng(seed + outer)
        for _, group in people.loc[people.split.eq('train')].groupby('label', sort=True):
            indices = inner_rng.permutation(group.index)
            for fold, chunk in enumerate(np.array_split(indices, N_FOLDS)):
                people.loc[chunk, 'cv_fold'] = fold
        result.append(people)
    return result


def assign_outer_rows(pool: pd.DataFrame, people: pd.DataFrame):
    """Assign by person before excluding test variants; never split recordings."""
    rows = pool.drop(columns=['split', 'cv_fold'], errors='ignore').merge(
        people, on=['person_id', 'label', 'label_binary'], how='left', validate='many_to_one')
    require(rows.split.notna().all(), 'Unknown source person or mismatched label')
    if 'origin' in rows:
        excluded = rows.loc[rows.split.eq('test') & rows.origin.eq('generated')].copy()
        rows = rows.drop(excluded.index).reset_index(drop=True)
    else:
        excluded = rows.iloc[:0].copy()
    validate_groups(rows)
    for split, count in (('train', 60), ('val', 20), ('test', 20)):
        require(rows.loc[rows.split.eq(split)].person_id.nunique() == count,
                f'Invalid {split} person count')
    return rows, excluded


def recording_pool(root: Path, source_root: Path | None = None) -> pd.DataFrame:
    """Recover omitted synthetic recordings from their original WAVs once."""
    pool = pd.read_csv(root / 'manifest.csv', dtype={'cv_fold': 'Int64'})
    if 'source_audio_id' not in pool:
        pool['source_audio_id'] = pool.source_path
    if 'origin' not in pool:
        pool['origin'] = 'real'
    for column in ('processed_path', 'audio_npy_path', 'image_npy_path', 'feature_npy_path'):
        if column in pool:
            pool[column] = pool[column].map(lambda value: str(root / value))
    excluded_csv = root / 'excluded_test_generated.csv'
    if excluded_csv.is_file():
        missing = pd.read_csv(excluded_csv, dtype={'cv_fold': 'Int64'})
        configured_source = json.loads((root / 'dataset_config.json').read_text()).get('source_root')
        filters = None
        records = []
        for record in missing.to_dict('records'):
            cache = root / 'outer_folds' / 'recordings'
            # Cached representations travel with ./artifacts/old_vowels_dataset;
            # the VPS does not need the source WAVs when both arrays are present.
            filename = Path(str(record['source_path']).replace('\\', '/')).stem + '.npy'
            cached_audio = cache / 'audio' / filename
            cached_image = cache / 'spectrogram' / filename
            if cached_audio.is_file() and cached_image.is_file():
                record['audio_npy_path'] = str(cached_audio)
                record['image_npy_path'] = record['feature_npy_path'] = str(cached_image)
                # Excluded historical rows have no processed WAV export.
                record['processed_path'] = ''
                records.append(record)
                continue
            if source_root is None:
                source_root = resolve_source_root(root, configured_source)
            source = Path(source_root) / record['source_path']
            require(hashlib.sha256(source.read_bytes()).hexdigest() == record['source_sha256'],
                    f'Source changed since historical inventory: {source}')
            with wave.open(str(source), 'rb') as audio:
                require((audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getnframes())
                        == (24000, 1, 2, 11520), f'Invalid source: {source}')
                waveform = np.frombuffer(audio.readframes(11520), dtype='<i2').astype(np.float32)[None] / 32768
            if filters is None:
                filters = mel_filters()
            for column, directory, array in (
                ('audio_npy_path', 'audio', waveform),
                ('image_npy_path', 'spectrogram', log_mel(waveform[0], filters)),
            ):
                path = cache / directory / (source.stem + '.npy')
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, array)
                record[column] = str(path)
            record['processed_path'] = str(source)
            record['feature_npy_path'] = record['image_npy_path']
            records.append(record)
        pool = pd.concat([pool, pd.DataFrame(records)], ignore_index=True)
    require(not pool.duplicated(['source_path']).any(), 'Duplicate source recording in pool')
    return pool


def export_protocol(rows: pd.DataFrame, people: pd.DataFrame, excluded: pd.DataFrame,
                    target: Path, feature_id: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    (target / 'verification.json').unlink(missing_ok=True)
    rows = rows.copy()
    for column in ('processed_path', 'audio_npy_path', 'image_npy_path', 'feature_npy_path'):
        if column in rows:
            rows[column] = rows[column].map(
                lambda value: Path(os.path.relpath(value, target)).as_posix() if value else '')
    rows.to_csv(target / 'manifest.csv', index=False)
    people.to_csv(target / 'people.csv', index=False)
    excluded.to_csv(target / 'excluded_test_generated.csv', index=False)
    verified_arrays = 0
    for csv_name, split, suffix, subset in partition_rows(rows):
        subset.to_csv(target / csv_name, index=False)
        for directory, column in (('arrays_audio', 'audio_npy_path'), ('arrays', 'image_npy_path')):
            folder = target / directory
            folder.mkdir(exist_ok=True)
            first = np.load(target / subset.iloc[0][column], allow_pickle=False)
            path = folder / f'X_{split}_{feature_id}{suffix}.npy'
            array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                             shape=(len(subset), *first.shape))
            for index, source in enumerate(subset[column]):
                value = np.load(target / source, allow_pickle=False)
                require(value.shape == first.shape and np.isfinite(value).all(), f'Invalid input: {source}')
                array[index] = value
            array.flush()
            del array
            labels = subset.label_binary.to_numpy(dtype=np.int64)
            label_path = folder / f'y_{split}_{feature_id}{suffix}.npy'
            np.save(label_path, labels)
            # Read back every row, including the internal folds, before certification.
            saved = np.load(path, mmap_mode='r')
            require(np.array_equal(np.load(label_path), labels), f'Labels differ: {path}')
            for index, source in enumerate(subset[column]):
                require(np.array_equal(saved[index], np.load(target / source)), f'Array row differs: {path}:{index}')
            del saved
            verified_arrays += 1
    (target / 'verification.json').write_text(json.dumps({
        'verified': True, 'person_leakage': False, 'people': 100,
        'split_people': {'train': 60, 'val': 20, 'test': 20},
        'internal_fold_people': {'train': 48, 'val': 12},
        'test_generated_audios': 0, 'excluded_test_generated_audios': len(excluded),
        'verified_feature_arrays': verified_arrays,
    }, indent=2) + '\n')


def prepare_outer_folds(root: Path, source_root: Path | None = None) -> None:
    root = Path(root).resolve()
    reference = pd.read_csv(root / 'people.csv', dtype={'cv_fold': 'Int64'})
    people_folds = make_outer_people(reference)
    pool = recording_pool(root, source_root)
    config_path = root / 'dataset_config.json'
    if not config_path.is_file():
        config_path = root / 'preprocessing_config.json'
    source_config = json.loads(config_path.read_text())
    source_config.setdefault('feature_id', 'vowels')
    for number, people in enumerate(people_folds, 1):
        rows, excluded = assign_outer_rows(pool, people)
        target = root / 'outer_folds' / f'fold_{number}'
        print(f'Exporting {root.name}, external fold {number}: 60/20/20 people', flush=True)
        export_protocol(rows, people, excluded, target, source_config['feature_id'])
        config = {**source_config, 'outer_fold': number, 'num_outer_folds': 5,
                  'train_fraction': .6, 'validation_fraction': .2, 'test_fraction': .2,
                  'excluded_test_generated_audios': len(excluded),
                  'assignment': 'rotating subject-disjoint external folds; historical test in fold 1'}
        (target / 'dataset_config.json').write_text(json.dumps(config, indent=2) + '\n')
        for name in ('feature_config.json', 'audio_config.json'):
            if (root / name).is_file():
                (target / name).write_bytes((root / name).read_bytes())
    print(f'Verified all five external folds: {root}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=Path('artifacts/old_vowels_dataset'))
    parser.add_argument('--source-root', type=Path, help='Optional original WAV directory; cached prepared arrays take precedence')
    args = parser.parse_args()
    prepare_outer_folds(args.dataset_root, args.source_root)
