import glob


def get_files(args, subject_id):
    """Return file lists for a given subject and dataset.

    MotorImagery3F / MotorMovement3F: returns (train_files, test_files) from separate directories.
    5F: returns (all_files, None) — data is split inside each file.
    """
    if args.dataset == "MotorImagery3F":
        train_path = f"./processed_datas/MotorImagery3F/S{subject_id}/OfflineImagery/*"
        test_path = f"./processed_datas/MotorImagery3F/S{subject_id}/OnlineImagery/*"
        return sorted(glob.glob(train_path)), sorted(glob.glob(test_path))

    elif args.dataset == "MotorMovement3F":
        train_path = f"./processed_datas/MotorMovement3F/S{subject_id}/OfflineMovement/*"
        test_path = f"./processed_datas/MotorMovement3F/S{subject_id}/OnlineMovement/*"
        return sorted(glob.glob(train_path)), sorted(glob.glob(test_path))

    elif args.dataset == "5F":
        all_path = "./processed_datas/5F/*"
        return sorted(glob.glob(all_path)), None
