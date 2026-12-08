import scipy.io as sio
from scipy.stats import zscore
from scipy.signal import resample, butter, sosfiltfilt


def process_data(data, sample_num):
    """Remove DC offset, downsample, and z-score normalize."""
    data = data - data.mean(axis=1, keepdims=True)
    data = resample(data, sample_num, t=None, axis=-1, window=None, domain='time')
    data = zscore(data, axis=-1)
    return data


def filter_data(data, fs=1024, lowcut=0.5, highcut=40, order=4):
    """Zero-phase bandpass filter via sosfiltfilt."""
    sos = butter(order, [lowcut, highcut], btype='band', fs=fs, output='sos')
    original_shape = data.shape
    time_points = original_shape[-1]
    data_2d = data.reshape(-1, time_points)
    filtered_2d = sosfiltfilt(sos, data_2d, axis=-1)
    return filtered_2d.reshape(original_shape)


def load_data(path, fs=1024, lowcut=0.5, highcut=40, order=4, sample_num=1400):
    """Load files for MotorImagery3F / MotorMovement3F"""
    mat = sio.loadmat(path)
    data = mat['data']
    data = filter_data(data, fs, lowcut, highcut, order)
    data = process_data(data, sample_num)
    label = mat['label'].reshape(-1)
    return data, label


def load_data_5f(path, fs=1000, lowcut=0.5, highcut=40, order=4, sample_num=400):
    """Load fiels for 5F"""
    mat = sio.loadmat(path)
    data = mat['data'][:, :-1, :]
    data = filter_data(data, fs, lowcut, highcut, order)
    data = resample(data, sample_num, t=None, axis=-1, window=None, domain='time')
    data = zscore(data, axis=-1)
    label = mat['label'].reshape(-1) - 1
    return data, label
