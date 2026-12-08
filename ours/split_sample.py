"""Split generated and ground-truth infrared images into separate folders for evaluation."""
import argparse
import os
import shutil


def clear_or_create_dir(path):
    if os.path.exists(path):
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
    else:
        os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Split FSFNet test outputs into real and fake infrared directories.')
    parser.add_argument('--input', required=True, help='Input directory containing test images (e.g., results/FSFNet/test_latest/images)')
    args = parser.parse_args()

    input_dir = os.path.normpath(args.input)
    fake_path = input_dir + '_fake'
    real_path = input_dir + '_real'

    clear_or_create_dir(fake_path)
    clear_or_create_dir(real_path)

    for name in sorted(os.listdir(input_dir)):
        src_path = os.path.join(input_dir, name)
        if not os.path.isfile(src_path):
            continue
        if 'real_B' in name:
            shutil.copy2(src_path, os.path.join(real_path, name))
        elif 'fake_B' in name:
            shutil.copy2(src_path, os.path.join(fake_path, name))


if __name__ == '__main__':
    main()

