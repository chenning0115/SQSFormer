"""
Create train/test split for hyperspectral datasets.

The split method used in this project:
- For each class, randomly select `num_per_class` pixels as training samples.
- All remaining pixels of each class are used as test samples.
- Pixels with label 0 (unlabeled) are excluded from both train and test.

The output .mat file contains:
- 'input': (H, W, C) - hyperspectral image data
- 'TR': (H, W) - binary mask, 1 for training pixels
- 'TE': (H, W) - binary mask, 1 for test pixels

File naming convention: {SIGN}_{NUM}_split.mat
  where SIGN is the dataset identifier (e.g., Indian, Pavia)
  and NUM is the number of training samples per class.

Example usage:
    python src/data_provider/create_split.py \
        --input Indian_pines_corrected.mat \
        --gt Indian_pines_gt.mat \
        --num_per_class 10 \
        --sign Indian \
        --output_dir data/Indian
"""
import os
import argparse
import numpy as np
import scipy.io as sio


def split_dataset(gt, num_per_class, seed=42):
    """
    For each class, randomly select `num_per_class` pixels as training.
    The remaining valid pixels of each class form the test set.

    Args:
        gt: (H, W) ground truth labels, 0 = unlabeled
        num_per_class: int, number of training samples per class
        seed: int, random seed for reproducibility

    Returns:
        TR: (H, W) training mask (1 = train pixel)
        TE: (H, W) test mask (1 = test pixel)
    """
    rng = np.random.RandomState(seed)
    classes = np.unique(gt[gt > 0])
    TR = np.zeros_like(gt, dtype=np.uint8)
    TE = np.zeros_like(gt, dtype=np.uint8)

    for cls in classes:
        rows, cols = np.where(gt == cls)
        total = len(rows)
        n_train = min(num_per_class, total)

        if total < num_per_class:
            print(f"Warning: class {cls} has only {total} sample(s); "
                  f"using all as training, none as test.")

        perm = rng.permutation(total)
        train_idx = perm[:n_train]
        test_idx = perm[n_train:]

        TR[rows[train_idx], cols[train_idx]] = 1
        TE[rows[test_idx], cols[test_idx]] = 1

        print(f"Class {cls:>2d}: total={total:5d}  train={n_train:3d}  test={total - n_train:5d}")

    return TR, TE


def save_split_mat(input_data, TR, TE, output_path):
    """Save split data in the format expected by the data loader."""
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sio.savemat(output_path, {'input': input_data, 'TR': TR, 'TE': TE})
    print(f"Saved split data to: {output_path}")


def load_mat_variable(mat_path, var_name=None):
    """Load a variable from a .mat file. If var_name is None, auto-detect."""
    mat = sio.loadmat(mat_path)
    if var_name:
        return mat[var_name]
    for k, v in mat.items():
        if not k.startswith('__'):
            return v
    raise ValueError(f"No usable variable found in {mat_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create a train/test split .mat file for HSI classification.")
    parser.add_argument('--input', required=True,
                        help='Path to the raw HSI .mat file')
    parser.add_argument('--gt', required=True,
                        help='Path to the ground-truth .mat file')
    parser.add_argument('--input_var', default=None,
                        help='Variable name inside the HSI .mat (auto-detect if omitted)')
    parser.add_argument('--gt_var', default=None,
                        help='Variable name inside the GT .mat (auto-detect if omitted)')
    parser.add_argument('--num_per_class', type=int, default=10,
                        help='Number of training samples per class (default: 10)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--sign', default='Indian',
                        help='Dataset identifier for the output filename (e.g., Indian, Pavia)')
    parser.add_argument('--output_dir', default='data',
                        help='Directory where the split .mat will be saved')
    args = parser.parse_args()

    print(f"Loading HSI from: {args.input}")
    input_data = load_mat_variable(args.input, args.input_var).astype(np.float32)

    print(f"Loading GT from: {args.gt}")
    gt = load_mat_variable(args.gt, args.gt_var).astype(np.uint8)

    print(f"HSI shape: {input_data.shape}  GT shape: {gt.shape}")
    assert input_data.shape[:2] == gt.shape, \
        f"Spatial size mismatch: HSI {input_data.shape[:2]} vs GT {gt.shape}"

    TR, TE = split_dataset(gt, args.num_per_class, seed=args.seed)

    output_filename = f"{args.sign}_{args.num_per_class}_split.mat"
    output_path = os.path.join(args.output_dir, output_filename)
    save_split_mat(input_data, TR, TE, output_path)

    total_train = int(TR.sum())
    total_test = int(TE.sum())
    total_valid = total_train + total_test
    print(f"\nSummary: valid={total_valid}  train={total_train}  test={total_test}")
    print(f"Output: {output_path}")


if __name__ == '__main__':
    main()
