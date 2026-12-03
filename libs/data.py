import numpy as np
import pandas as pd
import json
import hashlib
import config

class TimeBlockCV:
    def __init__(self, years, num_folds=5, spinup_years=None, spinup_until=None):
        self.num_folds = num_folds

        # Determine spinup years
        all_years = sorted(np.unique(np.array(years).astype(int)))
        if spinup_years is not None:
            spinup_years = list(sorted(set(spinup_years)))
        elif spinup_until is not None:
            spinup_years = [y for y in all_years if y < spinup_until]
        else:
            spinup_years = []

        self.spinup_years = list(map(int, spinup_years))

        # Remaining years used for CV
        self.unique_years = [y for y in all_years if y not in self.spinup_years]

        # Prepare folds
        self.fold_years = len(self.unique_years) // num_folds
        self.folds = self._generate_folds()

    # -----
    # Internal fold generation
    # -----
    def _generate_folds(self):
        return [
            self.unique_years[i:i + self.fold_years]
            for i in range(0, len(self.unique_years), self.fold_years)
        ]

    # -----
    # Get train/val/test years per fold
    # -----
    def get_masks(self, fold_idx, time_index=None, val_stride=4, val_offset=3):
        test_years = set(self.folds[fold_idx])
        non_test_years = [y for y in self.unique_years if y not in test_years]
        val_years = [y for i, y in enumerate(non_test_years) if (i % val_stride) == val_offset]
        train_years = [y for y in non_test_years if y not in val_years]

        result = {
            "years_train": list(map(int, train_years)),
            "years_val": list(map(int, val_years)),
            "years_test": sorted(map(int, test_years)),
        }

        if time_index is not None:
            result["spinup_mask"] = self.get_spinup_mask(time_index)

        return result

    # -----
    # Convert year list to mask
    # -----
    def get_mask(self, time_index, year_list):
        years = np.array([ts.year for ts in time_index])
        return np.isin(years, year_list)

    # -----
    # Get spinup mask
    # -----
    def get_spinup_mask(self, time_index):
        years = np.array([ts.year for ts in time_index])
        return np.isin(years, self.spinup_years)

    # -----
    # Convenience: get all masks (spinup/train/val/test)
    # -----
    def get_full_mask_dict(self, fold_idx, time_index, val_stride=4, val_offset=3):
        masks = self.get_masks(fold_idx, time_index, val_stride, val_offset)
        return {
            "spinup_mask": self.get_spinup_mask(time_index),
            "train_mask": self.get_mask(time_index, masks["years_train"]),
            "val_mask": self.get_mask(time_index, masks["years_val"]),
            "test_mask": self.get_mask(time_index, masks["years_test"]),
        }

    # -----
    # Print summary of current fold
    # -----
    def print_summary(self, fold_idx, valid_ids=None, time_index=None):
        m = self.get_masks(fold_idx)
        n_basins = len(valid_ids) if valid_ids is not None else "?"
        print("─" * 50)
        print(f"Cross-validation summary (Fold {fold_idx})  [temporal]")
        print(f"  Basins      : {n_basins}")
        print(f"  Spinup years: {self.spinup_years}")
        print(f"  Train years : {m['years_train']}")
        print(f"  Val years   : {m['years_val']}")
        print(f"  Test years  : {m['years_test']}")

class BaseSpatialCV:
    _train_dict = None   # optional train / val basins per fold

    def __init__(self, basin_ids, num_folds=5, spinup_until=None, seed=42):
        self.basin_ids = np.array(sorted(list(set(basin_ids))))
        self.num_folds = num_folds
        self.seed = seed
        self.spinup_until = spinup_until
        self.folds = self._generate_folds()
        
    def _generate_folds(self):
        raise NotImplementedError("Should have a subclass")
    
    def get_splits(self, fold_idx, val_ratio=0.1):
        test_ids = self.folds[fold_idx].tolist()
        non_test_ids = [b for b in self.basin_ids if b not in test_ids]
        if self._train_dict is not None:
            source = set(self._train_dict[fold_idx])
            non_test_ids = [b for b in non_test_ids if b in source]

        rng = np.random.default_rng(self.seed + fold_idx)
        shuffled_non_test = non_test_ids.copy()
        rng.shuffle(shuffled_non_test)

        num_val = int(len(shuffled_non_test) * val_ratio)
        num_val = max(num_val, 1)
        return {
            "train": shuffled_non_test[num_val:],
            "val": shuffled_non_test[:num_val],
            "test": test_ids
        }
    
    def print_summary(self, fold_idx, valid_ids, time_index):
        splits = self.get_splits(fold_idx)
        n_train = len([b for b in splits["train"] if b in valid_ids])
        n_val   = len([b for b in splits["val"]   if b in valid_ids])
        n_test  = len([b for b in splits["test"]  if b in valid_ids])
        years = np.array([ts.year for ts in time_index])
        spinup_years = sorted(set(years[years < self.spinup_until]))
        active_years = sorted(set(years[years >= self.spinup_until]))
        print("─" * 50)
        print(f"Cross-validation summary (Fold {fold_idx})")
        print(f">> Spinup years : {spinup_years[0]}–{spinup_years[-1]}  ({len(spinup_years)} years)")
        print(f">> Active years : {active_years[0]}–{active_years[-1]}  ({len(active_years)} years)")
        print(f">> Basins  train: {n_train} | val: {n_val} | test: {n_test}")
    
    def get_full_mask_dict(self, fold_idx, time_index):
        years = np.array([ts.year for ts in time_index])
        active_mask = years >= self.spinup_until
        return {
            "spinup_mask": ~active_mask, 
            "train_mask": active_mask, 
            "val_mask": active_mask, 
            "test_mask": active_mask
        }

class RandomSpatialCV(BaseSpatialCV):
    def _generate_folds(self):
        rng = np.random.default_rng(self.seed)
        shuffled = self.basin_ids.copy()
        rng.shuffle(shuffled)
        return np.array_split(shuffled, self.num_folds)


class PredefinedSpatialCV(BaseSpatialCV):
    """Spatial CV with predefined test basins per fold (fold_dict: {fold_idx: [basin_id, ...]}).
    train_dict: optional {fold_idx: [basin_id, ...]} restricting train / val basins."""
    def __init__(self, basin_ids, fold_dict, spinup_until=None, seed=42, train_dict=None):
        self._fold_dict = fold_dict
        self._train_dict = train_dict
        super().__init__(basin_ids, num_folds=len(fold_dict), spinup_until=spinup_until, seed=seed)

    def _generate_folds(self):
        return [np.array(self._fold_dict[i]) for i in sorted(self._fold_dict.keys())]


class AttributeProcessor:
    """Fixed normalization of static attributes: (x - offset) / scaler from config.ATTR_NORM."""
    def __init__(self, nn_attr_cols, passthrough_cols=None):
        self.nn_attr_cols     = list(nn_attr_cols)
        self.passthrough_cols = list(passthrough_cols) if passthrough_cols else []

    def compute_landcover(self, df):
        """Aggregate raw GLC percent columns into cover_* fractions (percent scale)."""
        df_proc = df.copy()
        try:
            df_proc['cover_forest'] = df_proc[[f'glc_pc_s{str(i).zfill(2)}' for i in [1,2,3,4,5,6,7,8,9,10]]].sum(axis=1)
            df_proc['cover_shrub']  = df_proc[[f'glc_pc_s{str(i).zfill(2)}' for i in [11,12,15]]].sum(axis=1)
            df_proc['cover_grass']  = df_proc[[f'glc_pc_s{str(i).zfill(2)}' for i in [13,14]]].sum(axis=1)
            df_proc['cover_crop']   = df_proc[[f'glc_pc_s{str(i).zfill(2)}' for i in [16,17,18]]].sum(axis=1)
            df_proc['cover_others'] = df_proc[[f'glc_pc_s{str(i).zfill(2)}' for i in [19,20,21,22]]].sum(axis=1)
        except KeyError:
            pass  # global grid path — cover_* columns already present
        return df_proc

    def transform(self, df):
        df_proc = self.compute_landcover(df)

        out = {}
        for c in self.passthrough_cols:
            out[f"{c}_raw"] = df_proc[c].values
        for c in self.nn_attr_cols:
            col = df_proc[c].copy()
            if "ele" in c.lower():
                col = np.sqrt(col.clip(lower=0, upper=5000))
            elif "area" in c.lower():
                col = np.log1p(col.clip(lower=0))
            offset, scaler = config.ATTR_NORM[c]
            out[f"{c}_normed"] = (col.values - offset) / scaler
        return pd.DataFrame(out, index=df_proc.index)


def get_config_hash(config_dict):
    config_str = json.dumps(config_dict, sort_keys=True)
    return hashlib.md5(config_str.encode("utf-8")).hexdigest()

