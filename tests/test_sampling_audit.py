"""
Testes de auditoria e consistência da amostragem de pixels (Testes A–E)
para os experimentos Random Forest (E1–E10).

Não altera o mecanismo de amostragem em `src/`; apenas instrumenta em memória
`src.model.data_preparation.sample_pixels` para auditar os índices lineares
efetivamente selecionados por imagem.
"""

import itertools
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import src.model.data_preparation as dp
from src.model.config import EXPERIMENT_ORDER


def capture_sampling_records(
    dataset_path: Path,
    *,
    experiment: str,
    split: str,
    n_road: int = 40,
    n_background: int = 120,
    random_state: int = 42,
    preprocessed_paths: dict[str, Path] | None = None,
):
    """Executa `build_rf_dataset()` registrando índices e rótulos por imagem."""
    from dataset.dataset import load_dataset

    image_paths, _ = load_dataset(str(dataset_path), split=split)
    stems_iter = iter([Path(p).stem for p in image_paths])
    records: dict[str, dict] = {}

    orig_sample = dp.sample_pixels

    def _wrapped(mask, *, n_road=200, n_background=600, rng=None):
        selected, y = orig_sample(
            mask, n_road=n_road, n_background=n_background, rng=rng
        )
        img_id = next(stems_iter)
        records[img_id] = {
            "image_id": img_id,
            "pixel_indices": selected.copy(),
            "labels": y.copy(),
            "n_road": int(np.sum(y == 1)),
            "n_background": int(np.sum(y == 0)),
        }
        return selected, y

    dp.sample_pixels = _wrapped
    try:
        X, y, image_ids = dp.build_rf_dataset(
            dataset_path,
            experiment=experiment,
            split=split,
            n_road=n_road,
            n_background=n_background,
            random_state=random_state,
            preprocessed_paths=preprocessed_paths,
            verbose=False,
        )
    finally:
        dp.sample_pixels = orig_sample

    return records, X, y, image_ids


def compare_sampling_records(rec_a: dict[str, dict], rec_b: dict[str, dict]) -> dict:
    """Calcula interseção, união, diferenças, Jaccard e igualdade de rótulos (geral, estrada e fundo)."""
    ids_a = list(rec_a.keys())
    ids_b = list(rec_b.keys())
    if ids_a != ids_b:
        raise AssertionError(f"Ordem ou conjunto de imagens diferente: {ids_a} vs {ids_b}")

    buckets = {
        "all": {"identical": 0, "different": 0, "intersection": 0, "union": 0, "jaccards": []},
        "road": {"identical": 0, "different": 0, "intersection": 0, "union": 0, "jaccards": []},
        "background": {"identical": 0, "different": 0, "intersection": 0, "union": 0, "jaccards": []},
    }
    exact_order_images = 0
    matched_total = 0
    matched_labels_eq = 0

    for img_id in ids_a:
        idx_a, y_a = rec_a[img_id]["pixel_indices"], rec_a[img_id]["labels"]
        idx_b, y_b = rec_b[img_id]["pixel_indices"], rec_b[img_id]["labels"]

        if np.array_equal(idx_a, idx_b) and np.array_equal(y_a, y_b):
            exact_order_images += 1

        map_a = dict(zip(idx_a.tolist(), y_a.tolist()))
        map_b = dict(zip(idx_b.tolist(), y_b.tolist()))

        for name, sa, sb in (
            ("all", set(map_a), set(map_b)),
            ("road", {k for k, v in map_a.items() if v == 1}, {k for k, v in map_b.items() if v == 1}),
            ("background", {k for k, v in map_a.items() if v == 0}, {k for k, v in map_b.items() if v == 0}),
        ):
            inter = len(sa & sb)
            union = len(sa | sb)
            diff = len(sa ^ sb)
            j = (inter / union) if union > 0 else 1.0
            buckets[name]["identical"] += inter
            buckets[name]["different"] += diff
            buckets[name]["intersection"] += inter
            buckets[name]["union"] += union
            buckets[name]["jaccards"].append(j)

        common = set(map_a) & set(map_b)
        matched_total += len(common)
        matched_labels_eq += sum(1 for k in common if map_a[k] == map_b[k])

    out = {
        "n_images": len(ids_a),
        "exact_order_images": exact_order_images,
        "label_equality_rate": (matched_labels_eq / matched_total) if matched_total else 1.0,
    }
    for name, b in buckets.items():
        out[name] = {
            "identical": b["identical"],
            "different": b["different"],
            "intersection": b["intersection"],
            "union": b["union"],
            "jaccard_global": (b["intersection"] / b["union"]) if b["union"] else 1.0,
            "jaccard_mean": float(np.mean(b["jaccards"])),
            "jaccard_min": float(np.min(b["jaccards"])),
        }
    return out


def _build_synthetic_audit_fixture(root: Path, *, h: int = 40, w: int = 48, n_images: int = 4):
    """Cria dataset sintético com valores espacialmente únicos por (row, col) e canal."""
    ds_root = root / "dataset"
    out_root = root / "output"
    rows = []

    split = "train"
    (ds_root / "tiff" / split).mkdir(parents=True, exist_ok=True)
    (ds_root / "tiff" / f"{split}_labels").mkdir(parents=True, exist_ok=True)
    for filt in ("Sobel", "LoG0_8", "LoG1_0", "Bilateral_d1_0_r20"):
        (out_root / filt / split).mkdir(parents=True, exist_ok=True)

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    for i in range(n_images):
        stem = f"img_{i:03d}"
        # Máscara não retangular diferente por imagem (garante road e background)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[(yy + xx + i * 3) % 5 == 0] = 255

        # Imagem BGR com valores determinísticos únicos por coordenada e canal
        b_ch = ((yy * 3 + i * 7) % 256).astype(np.uint8)
        g_ch = ((xx * 4 + i * 11) % 256).astype(np.uint8)
        r_ch = (((yy + xx) * 2 + i * 13) % 256).astype(np.uint8)
        img_bgr = np.stack([b_ch, g_ch, r_ch], axis=2)

        rel_img = f"tiff/{split}/{stem}.tiff"
        rel_lbl = f"tiff/{split}_labels/{stem}.tif"
        cv2.imwrite(str(ds_root / rel_img), img_bgr)
        cv2.imwrite(str(ds_root / rel_lbl), mask)

        rows.append(
            {
                "image_id": stem,
                "split": split,
                "tiff_image_path": rel_img,
                "tif_label_path": rel_lbl,
            }
        )

        # Mapas pré-processados com valores espacialmente identificáveis em float32
        gx = (yy * 1.5 - xx * 0.5 + i).astype(np.float32)
        gy = (-yy * 0.25 + xx * 2.0 - i).astype(np.float32)
        mag = np.sqrt(gx**2 + gy**2).astype(np.float32)
        np.savez(out_root / "Sobel" / split / f"{stem}.npz", gx=gx, gy=gy, magnitude=mag)

        log08 = (np.sin(yy * 0.3 + i) - np.cos(xx * 0.2)).astype(np.float32)
        log10 = (np.cos(yy * 0.25) + np.sin(xx * 0.35 - i)).astype(np.float32)
        np.save(out_root / "LoG0_8" / split / f"{stem}.npy", log08)
        np.save(out_root / "LoG1_0" / split / f"{stem}.npy", log10)

        bilateral = np.stack(
            [b_ch.astype(np.float32) + 0.1, g_ch.astype(np.float32) + 0.2, r_ch.astype(np.float32) + 0.3],
            axis=2,
        )
        np.save(out_root / "Bilateral_d1_0_r20" / split / f"{stem}.npy", bilateral)

    pd.DataFrame(rows).to_csv(ds_root / "metadata.csv", index=False)
    return ds_root, out_root


class TestSamplingAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.ds_root, cls.out_root = _build_synthetic_audit_fixture(cls.root)
        cls.pre_paths = dp.resolve_preprocessed_paths(cls.out_root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_A_repeatability(self):
        """Teste A — Duas execuções com a mesma configuração selecionam pixels idênticos."""
        rec1, X1, y1, ids1 = capture_sampling_records(
            self.ds_root, experiment="E2", split="train", preprocessed_paths=self.pre_paths
        )
        rec2, X2, y2, ids2 = capture_sampling_records(
            self.ds_root, experiment="E2", split="train", preprocessed_paths=self.pre_paths
        )
        cmp = compare_sampling_records(rec1, rec2)
        self.assertEqual(cmp["exact_order_images"], cmp["n_images"])
        self.assertEqual(cmp["all"]["jaccard_global"], 1.0)
        self.assertEqual(cmp["road"]["jaccard_global"], 1.0)
        self.assertEqual(cmp["background"]["jaccard_global"], 1.0)
        self.assertEqual(cmp["all"]["different"], 0)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(ids1, ids2)

    def test_B_consistency_across_all_ten_experiments(self):
        """Teste B — Todos os 10 experimentos (E1–E10) selecionam os mesmos índices por imagem."""
        all_recs = {}
        for exp in EXPERIMENT_ORDER:
            rec, _, _, _ = capture_sampling_records(
                self.ds_root, experiment=exp, split="train", preprocessed_paths=self.pre_paths
            )
            all_recs[exp] = rec

        for ea, eb in itertools.combinations(EXPERIMENT_ORDER, 2):
            cmp = compare_sampling_records(all_recs[ea], all_recs[eb])
            self.assertEqual(cmp["exact_order_images"], cmp["n_images"], f"Divergência {ea} vs {eb}")
            self.assertEqual(cmp["all"]["jaccard_global"], 1.0, f"Jaccard all != 1 em {ea} vs {eb}")
            self.assertEqual(cmp["road"]["jaccard_global"], 1.0, f"Jaccard road != 1 em {ea} vs {eb}")
            self.assertEqual(cmp["background"]["jaccard_global"], 1.0, f"Jaccard bg != 1 em {ea} vs {eb}")
            self.assertEqual(cmp["label_equality_rate"], 1.0, f"Labels diferem em {ea} vs {eb}")

    def test_C_experiment_execution_order_independence(self):
        """Teste C — Ordem de execução dos experimentos não altera a amostragem."""
        forward = ("E1", "E2", "E3", "E6", "E10")
        reverse = tuple(reversed(forward))

        rec_fwd = {
            exp: capture_sampling_records(
                self.ds_root, experiment=exp, split="train", preprocessed_paths=self.pre_paths
            )[0]
            for exp in forward
        }
        rec_rev = {
            exp: capture_sampling_records(
                self.ds_root, experiment=exp, split="train", preprocessed_paths=self.pre_paths
            )[0]
            for exp in reverse
        }

        for exp in forward:
            cmp = compare_sampling_records(rec_fwd[exp], rec_rev[exp])
            self.assertEqual(cmp["exact_order_images"], cmp["n_images"])
            self.assertEqual(cmp["all"]["jaccard_global"], 1.0)

    def test_D_label_integrity(self):
        """Teste D — Rótulos correspondem à máscara 2D (row, col) e são idênticos entre experimentos."""
        from dataset.dataset import load_dataset

        img_paths, lbl_paths = load_dataset(str(self.ds_root), split="train")
        masks = {Path(p).stem: dp.load_binary_mask(l) for p, l in zip(img_paths, lbl_paths)}

        ref_y = None
        ref_ids = None
        for exp in ("E1", "E2", "E5", "E6", "E7", "E10"):
            recs, _, y, image_ids = capture_sampling_records(
                self.ds_root, experiment=exp, split="train", preprocessed_paths=self.pre_paths
            )
            if ref_y is None:
                ref_y, ref_ids = y, image_ids
            else:
                np.testing.assert_array_equal(y, ref_y)
                np.testing.assert_array_equal(image_ids, ref_ids)

            offset = 0
            for img_p in img_paths:
                stem = Path(img_p).stem
                rec = recs[stem]
                n = len(rec["pixel_indices"])
                mask = masks[stem]
                _, W = mask.shape
                rows = rec["pixel_indices"] // W
                cols = rec["pixel_indices"] % W
                np.testing.assert_array_equal(y[offset : offset + n], mask[rows, cols])
                np.testing.assert_array_equal(image_ids[offset : offset + n], np.full(n, stem))
                offset += n

    def test_E_feature_spatial_and_channel_alignment(self):
        """Teste E — Cada linha de `X` coincide com a coordenada 2D (row, col) em todos os canais."""
        from dataset.dataset import load_dataset

        img_paths, _ = load_dataset(str(self.ds_root), split="train")

        for exp in EXPERIMENT_ORDER:
            recs, X, _, _ = capture_sampling_records(
                self.ds_root, experiment=exp, split="train", preprocessed_paths=self.pre_paths
            )
            pre_idx = dp.load_experiment_preprocessed(
                exp, split="train", preprocessed_paths=self.pre_paths
            )
            cfg = dp.RF_EXPERIMENTS[exp]
            offset = 0

            for img_p in img_paths:
                img_p = Path(img_p)
                stem = img_p.stem
                rec = recs[stem]
                n = len(rec["pixel_indices"])
                X_slice = X[offset : offset + n]
                offset += n

                img_bgr = dp.load_image_bgr(img_p)
                _, W, _ = img_bgr.shape
                rows = rec["pixel_indices"] // W
                cols = rec["pixel_indices"] % W

                img_pre = dp.load_image_preprocessed_dict(pre_idx, img_p)
                expected_parts = []
                if cfg["base"] == "original":
                    expected_parts.append(img_bgr[rows, cols, :].astype(np.float32))
                else:
                    bila = dp.get_preprocessed_features(img_pre["bilateral"], img_p)
                    expected_parts.append(np.asarray(bila)[rows, cols, :].astype(np.float32))

                for fname in cfg["features"]:
                    proc = dp.get_preprocessed_features(img_pre[fname], img_p)
                    if fname == "sobel":
                        for k in ("gx", "gy", "magnitude"):
                            expected_parts.append(proc[k][rows, cols].astype(np.float32)[:, None])
                    else:
                        expected_parts.append(proc[rows, cols].astype(np.float32)[:, None])

                expected_X = np.concatenate(expected_parts, axis=1)
                np.testing.assert_allclose(X_slice, expected_X, rtol=0, atol=0)

    def test_F_documents_sequential_rng_sensitivity_to_image_order(self):
        """Diagnóstico: demonstra que alterar a ordem das imagens altera os pixels no fluxo atual."""
        from dataset.dataset import load_dataset

        img_paths, lbl_paths = load_dataset(str(self.ds_root), split="train")
        masks = {Path(p).stem: dp.load_binary_mask(l) for p, l in zip(img_paths, lbl_paths)}
        stems = [Path(p).stem for p in img_paths]

        def _sample_in_order(order):
            rng = np.random.default_rng(42)
            out = {}
            for s in order:
                idx, y = dp.sample_pixels(masks[s], n_road=40, n_background=120, rng=rng)
                out[s] = {"pixel_indices": idx, "labels": y}
            return out

        rec_a = _sample_in_order(stems)
        rec_b_raw = _sample_in_order(list(reversed(stems)))
        rec_b = {s: rec_b_raw[s] for s in stems}

        cmp = compare_sampling_records(rec_a, rec_b)
        self.assertLess(cmp["all"]["jaccard_global"], 1.0)
        self.assertEqual(cmp["exact_order_images"], 0)

    def test_G_sampling_manifest_roundtrip_and_zero_resampling_across_experiments(self):
        """Com sampling_manifest, sample_pixels() não é chamado novamente e todos E1–E10 usam os mesmos índices."""
        manifest_dir = self.root / "manifest_cache"
        manifest = dp.build_or_load_sampling_manifest(
            self.ds_root,
            split="train",
            cache_dir=manifest_dir,
            n_road=40,
            n_background=120,
            random_state=42,
            verbose=False,
        )
        manifest_file = manifest_dir / "sampling_manifest_train_r40_b120_s42.npz"
        self.assertTrue(manifest_file.is_file())

        reloaded = dp.load_sampling_manifest(manifest_file)
        self.assertEqual(list(manifest.keys()), list(reloaded.keys()))
        for img_id in manifest:
            np.testing.assert_array_equal(manifest[img_id]["pixel_indices"], reloaded[img_id]["pixel_indices"])
            np.testing.assert_array_equal(manifest[img_id]["labels"], reloaded[img_id]["labels"])
            self.assertEqual(manifest[img_id]["shape"], reloaded[img_id]["shape"])

        # Garante que sample_pixels NÃO é chamado durante build_rf_dataset quando manifest é fornecido
        orig_sample = dp.sample_pixels

        def _forbid_sample(*args, **kwargs):
            raise AssertionError("sample_pixels() não deve ser chamado quando sampling_manifest é fornecido!")

        dp.sample_pixels = _forbid_sample
        try:
            ref_y = None
            ref_ids = None
            ref_pix = None
            for exp in EXPERIMENT_ORDER:
                X, y, ids, pix = dp.build_rf_dataset(
                    self.ds_root,
                    experiment=exp,
                    split="train",
                    n_road=40,
                    n_background=120,
                    random_state=42,
                    preprocessed_paths=self.pre_paths,
                    sampling_manifest=reloaded,
                    return_pixel_indices=True,
                    verbose=False,
                )
                self.assertEqual(X.shape[0], len(y))
                if ref_y is None:
                    ref_y, ref_ids, ref_pix = y, ids, pix
                else:
                    np.testing.assert_array_equal(y, ref_y)
                    np.testing.assert_array_equal(ids, ref_ids)
                    np.testing.assert_array_equal(pix, ref_pix)
        finally:
            dp.sample_pixels = orig_sample

    def test_H_sampling_manifest_immune_to_image_order_and_missing_image(self):
        """Com seed derivada por image_id no manifesto, reordenar ou omitir 1 imagem mantém Jaccard = 1.0."""
        meta_path = self.ds_root / "metadata.csv"
        orig_df = pd.read_csv(meta_path)

        m_orig = dp.build_sampling_manifest(
            self.ds_root, split="train", n_road=40, n_background=120, random_state=42
        )

        # Cria diretórios alternativos com metadata invertido e sem a 1ª imagem (usando symlinks para tiff/)
        alt_rev = self.root / "ds_rev"
        alt_drop = self.root / "ds_drop"
        for alt_dir, df_mod in (
            (alt_rev, orig_df.iloc[::-1].reset_index(drop=True)),
            (alt_drop, orig_df.iloc[1:].reset_index(drop=True)),
        ):
            alt_dir.mkdir(exist_ok=True)
            tiff_link = alt_dir / "tiff"
            if not tiff_link.exists():
                tiff_link.symlink_to(self.ds_root / "tiff")
            df_mod.to_csv(alt_dir / "metadata.csv", index=False)

        m_rev = dp.build_sampling_manifest(
            alt_rev, split="train", n_road=40, n_background=120, random_state=42
        )
        m_drop = dp.build_sampling_manifest(
            alt_drop, split="train", n_road=40, n_background=120, random_state=42
        )

        # Compara nas mesmas imagens: deve ser Jaccard = 1.000000 e ordem exata idêntica
        stems = list(m_orig.keys())
        cmp_rev = compare_sampling_records(m_orig, {s: m_rev[s] for s in stems})
        self.assertEqual(cmp_rev["exact_order_images"], len(stems))
        self.assertEqual(cmp_rev["all"]["jaccard_global"], 1.0)
        self.assertEqual(cmp_rev["road"]["jaccard_global"], 1.0)
        self.assertEqual(cmp_rev["background"]["jaccard_global"], 1.0)

        tail = stems[1:]
        cmp_drop = compare_sampling_records(
            {s: m_orig[s] for s in tail}, {s: m_drop[s] for s in tail}
        )
        self.assertEqual(cmp_drop["exact_order_images"], len(tail))
        self.assertEqual(cmp_drop["all"]["jaccard_global"], 1.0)
        self.assertEqual(cmp_drop["road"]["jaccard_global"], 1.0)
        self.assertEqual(cmp_drop["background"]["jaccard_global"], 1.0)

        # Cache .npz também persiste pixel_indices rastreáveis e compatíveis com o manifesto
        cache_dir = self.root / "cache_with_manifest"
        X_c, y_c, ids_c = dp.build_or_load_cached_dataset(
            self.ds_root,
            experiment="E2",
            split="train",
            cache_dir=cache_dir,
            n_road=40,
            n_background=120,
            random_state=42,
            preprocessed_paths=self.pre_paths,
            sampling_manifest=m_orig,
            verbose=False,
        )
        cache_file = cache_dir / "E2_train_r40_b120_s42.npz"
        with np.load(cache_file, allow_pickle=False) as arc:
            self.assertIn("pixel_indices", arc.files)
            expected_pix = np.concatenate([m_orig[s]["pixel_indices"] for s in stems])
            np.testing.assert_array_equal(arc["pixel_indices"], expected_pix)
            np.testing.assert_array_equal(arc["y"], y_c)
            np.testing.assert_array_equal(arc["image_ids"], ids_c)
            self.assertEqual(arc["X"].shape, X_c.shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)
