import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="EEG Motor Decoding")

    parser.add_argument('--dataset', type=str, default='MotorImagery3F', help='select dataset')

    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--sample_num', type=int, default=1400, help='Number of time samples per trial')
    parser.add_argument('--fs', type=int, default=1024, help='Sampling frequency (Hz)')
    parser.add_argument('--lowcut', type=float, default=0.5, help='Bandpass filter lowcut frequency')
    parser.add_argument('--highcut', type=float, default=40.0, help='Bandpass filter highcut frequency')
    parser.add_argument('--filter_order', type=int, default=4, help='Bandpass filter order')
    parser.add_argument('--n_classes', type=int, default=3, help='Number of target classes')
    parser.add_argument('--valid_size', type=float, default=0.1, help='Validation set split ratio')


    parser.add_argument('--num_chan', type=int, default=128, help='Number of EEG channels')
    parser.add_argument('--depth', type=int, default=5, help='Depth of the MambaCnn model')


    parser.add_argument('--epochs', type=int, default=300, help='Total training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training and validation')
    parser.add_argument('--max_weight',type=float, default=0.1, help='Max weight parameter for SupConLoss')

    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-3, help='Weight decay for Adam optimizer')
    parser.add_argument('--step_size', type=int, default=50, help='Step size for StepLR scheduler')
    parser.add_argument('--gamma', type=float, default=0.8, help='Gamma decay for StepLR scheduler')

    parser.add_argument('--save_dir', type=str, default='../results/FASTBiMamba', help='Directory to save results')
    parser.add_argument('--patience', type=int, default=50, help='Early stopping patience')
    return parser.parse_args()
