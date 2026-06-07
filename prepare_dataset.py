"""
Data Preparation Script for OpenMultiModalLiverCirrhosisDataset

This script helps organize and validate the downloaded dataset from Zenodo.
Run this after downloading and extracting the dataset files.
"""

import argparse
import glob
import os
import shutil
from collections import defaultdict
import pandas as pd


def validate_dataset_structure(data_dir: str) -> dict:
    """Validate the dataset structure and return statistics."""
    print(f"Validating dataset in: {data_dir}")

    # Find all .npy files
    npy_files = glob.glob(os.path.join(data_dir, "*.npy"))
    print(f"Found {len(npy_files)} .npy files")

    # Group files by patient and modality
    patients = defaultdict(dict)
    modalities = ['CT', 'MRI', 'Ultrasound']

    for file_path in npy_files:
        filename = os.path.basename(file_path)
        if not filename.startswith('PAT_'):
            continue

        parts = filename.replace('.npy', '').split('_')
        if len(parts) >= 3:
            patient_id = parts[1]
            modality = parts[2]

            if modality in modalities:
                patients[patient_id][modality] = file_path

    # Validate completeness
    complete_patients = 0
    incomplete_patients = []

    for patient_id, modalities_dict in patients.items():
        if len(modalities_dict) == 3:  # All three modalities
            complete_patients += 1
        else:
            incomplete_patients.append((patient_id, list(modalities_dict.keys())))

    print(f"Complete patients (all 3 modalities): {complete_patients}")
    print(f"Incomplete patients: {len(incomplete_patients)}")

    if incomplete_patients:
        print("\nIncomplete patients:")
        for patient_id, available_mods in incomplete_patients[:10]:  # Show first 10
            print(f"  {patient_id}: {available_mods}")
        if len(incomplete_patients) > 10:
            print(f"  ... and {len(incomplete_patients) - 10} more")

    # Check file sizes and shapes
    print("\nChecking file sizes and shapes...")
    sample_files = npy_files[:5]  # Check first 5 files

    import numpy as np
    for file_path in sample_files:
        try:
            data = np.load(file_path)
            filename = os.path.basename(file_path)
            print(f"  {filename}: shape={data.shape}, dtype={data.dtype}, "
                  f"range=[{data.min():.3f}, {data.max():.3f}], "
                  f"size={os.path.getsize(file_path)/1024/1024:.1f}MB")
        except Exception as e:
            print(f"  Error loading {filename}: {e}")

    stats = {
        'total_files': len(npy_files),
        'complete_patients': complete_patients,
        'incomplete_patients': len(incomplete_patients),
        'expected_total': 1080 * 3  # 1080 patients × 3 modalities
    }

    return stats


def create_metadata_template(data_dir: str, output_path: str):
    """Create a metadata template CSV file."""
    print(f"Creating metadata template: {output_path}")

    # Get all patient IDs
    npy_files = glob.glob(os.path.join(data_dir, "PAT_*.npy"))
    patient_ids = set()

    for file_path in npy_files:
        filename = os.path.basename(file_path)
        parts = filename.replace('.npy', '').split('_')
        if len(parts) >= 2:
            patient_ids.add(parts[1])

    patient_ids = sorted(list(patient_ids))

    # Create template dataframe
    metadata = []
    for patient_id in patient_ids:
        metadata.append({
            'patient_id': f'PAT_{patient_id}',
            'fibrosis_stage': 'F0',  # Default, needs to be filled
            'cirrhosis_label': 0,    # 0 = no cirrhosis, 1 = cirrhosis
            'age': 50,               # Default age
            'sex': 'M',              # M = male, F = female
            'split': 'train'         # train, validation, test
        })

    df = pd.DataFrame(metadata)
    df.to_csv(output_path, index=False)
    print(f"Created template with {len(metadata)} patients")


def organize_dataset(data_dir: str, output_dir: str):
    """Organize dataset into train/val/test splits."""
    print(f"Organizing dataset from {data_dir} to {output_dir}")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Create subdirectories
    for split in ['train', 'validation', 'test']:
        split_dir = os.path.join(output_dir, split)
        os.makedirs(split_dir, exist_ok=True)

        for modality in ['CT', 'MRI', 'Ultrasound']:
            os.makedirs(os.path.join(split_dir, modality), exist_ok=True)

    print("Dataset organization structure created.")
    print("You need to:")
    print("1. Fill in the metadata.csv with correct labels and splits")
    print("2. Move files to appropriate train/validation/test directories")
    print("3. Update the data loading code to use the new structure")


def main():
    parser = argparse.ArgumentParser(description="Prepare OpenMultiModalLiverCirrhosisDataset")
    parser.add_argument('--data-dir', required=True,
                       help='Directory containing the extracted dataset')
    parser.add_argument('--validate', action='store_true',
                       help='Validate dataset structure')
    parser.add_argument('--create-metadata', action='store_true',
                       help='Create metadata template')
    parser.add_argument('--organize', action='store_true',
                       help='Organize dataset into train/val/test structure')
    parser.add_argument('--output-dir', default='./organized_data',
                       help='Output directory for organized data')

    args = parser.parse_args()

    if args.validate:
        stats = validate_dataset_structure(args.data_dir)
        print("\nDataset Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        expected = stats['expected_total']
        actual = stats['total_files']
        if actual == expected:
            print("✓ Dataset appears complete!")
        else:
            print(f"⚠ Dataset incomplete: expected {expected} files, found {actual}")

    if args.create_metadata:
        output_path = os.path.join(args.data_dir, 'metadata_template.csv')
        create_metadata_template(args.data_dir, output_path)

    if args.organize:
        organize_dataset(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()