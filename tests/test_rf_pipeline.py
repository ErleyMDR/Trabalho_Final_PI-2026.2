"""
Testes unitários e de integração do pipeline Random Forest (E1–E10),
cobrindo preparação de dados, modelo CPU, avaliação completa em lotes,
varredura multi-limiar, métricas, CLI end-to-end e integridade do notebook Colab.
"""

import ast
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.metrics import (
    ProbMomentsAccumulator,
    binary_prediction_entropy,
    calculate_metrics,
    descriptive_prob_stats,
    metrics_from_confusion,
)
from src.model.config import EXPERIMENT_FEATURE_NAMES, EXPERIMENT_ORDER
from src.model.data_preparation import (
    build_or_load_cached_dataset,
    build_rf_dataset,
    load_experiment_preprocessed,
    resolve_preprocessed_paths,
)
from src.model.evaluation import (
    evaluate_full_split,
    evaluate_sampled_split,
    predict_full_image_proba,
    select_best_threshold,
    verify_dataset_integrity,
)
from src.model.model import RFModelWrapper, create_rf_model
from src.scripts.experiments.run_rf_experiments import main as cli_main


def _create_synthetic_dataset(root: Path, *, h: int = 32, w: int = 32, n_per_split: int = 3):
    """Cria mini-dataset sintético estruturado exatamente como o real."""
    ds_root = root / "massachusetts-roads-dataset"
    out_root = root / "output"
    rng = np.random.default_rng(123)

    rows = []
    for split in ("train", "val", "test"):
        img_dir = ds_root / "tiff" / split
        lbl_dir = ds_root / "tiff" / f"{split}_labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for filt in ("Sobel", "LoG0_8", "LoG1_0", "Bilateral_d1_0_r20"):
            (out_root / filt / split).mkdir(parents=True, exist_ok=True)

        for i in range(n_per_split):
            stem = f"{split}_img_{i:02d}"
            # Máscara com faixa diagonal de estrada (garante 0 e 1 presentes)
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[:, w // 3 : w // 3 + 6] = 255

            # Imagem sintética com sinal discriminativo nos canais BGR
            img = rng.integers(10, 80, size=(h, w, 3), dtype=np.uint8)
            img[mask > 0] = rng.integers(160, 240, size=(int((mask > 0).sum()), 3), dtype=np.uint8)

            rel_img = f"tiff/{split}/{stem}.tiff"
            rel_lbl = f"tiff/{split}_labels/{stem}.tif"
            cv2.imwrite(str(ds_root / rel_img), img)
            cv2.imwrite(str(ds_root / rel_lbl), mask)

            rows.append(
                {
                    "image_id": stem,
                    "split": split,
                    "tiff_image_path": rel_img,
                    "tif_label_path": rel_lbl,
                }
            )

            # Pré-processamentos sintéticos com formatos idênticos aos reais
            gx = rng.normal(0, 10, size=(h, w)).astype(np.float32)
            gy = rng.normal(0, 10, size=(h, w)).astype(np.float32)
            mag = np.sqrt(gx**2 + gy**2).astype(np.float32)
            np.savez(out_root / "Sobel" / split / f"{stem}.npz", gx=gx, gy=gy, magnitude=mag)

            log08 = rng.normal(0, 5, size=(h, w)).astype(np.float32)
            log10 = rng.normal(0, 4, size=(h, w)).astype(np.float32)
            np.save(out_root / "LoG0_8" / split / f"{stem}.npy", log08)
            np.save(out_root / "LoG1_0" / split / f"{stem}.npy", log10)

            bilateral = (img.astype(np.float32) * 0.95 + rng.normal(0, 1, size=(h, w, 3))).astype(
                np.float32
            )
            np.save(out_root / "Bilateral_d1_0_r20" / split / f"{stem}.npy", bilateral)

    pd.DataFrame(rows).to_csv(ds_root / "metadata.csv", index=False)
    return ds_root, out_root


class TestRFPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmpdir.name)
        cls.ds_root, cls.out_root = _create_synthetic_dataset(cls.tmp)
        cls.pre_paths = resolve_preprocessed_paths(cls.out_root)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_metrics_key_and_edge_cases(self):
        gt = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
        pred = np.array([[1, 0, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
        m = calculate_metrics(pred, gt)
        self.assertIn("precision", m)
        self.assertNotIn("precision_m", m)
        self.assertEqual((m["tp"], m["tn"], m["fp"], m["fn"]), (1, 5, 1, 1))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)
        self.assertAlmostEqual(m["iou"], 1 / 3)
        self.assertAlmostEqual(m["pred_road_ratio"], 2 / 8)
        self.assertAlmostEqual(m["gt_road_ratio"], 2 / 8)

        # Caso extremo: máscara toda zero
        empty = metrics_from_confusion(0, 100, 0, 0)
        self.assertEqual(empty["f1"], 0.0)
        self.assertEqual(empty["iou"], 0.0)

    def test_integrity_and_all_experiments_feature_shapes(self):
        report = verify_dataset_integrity(
            self.ds_root, preprocessed_paths=self.pre_paths, experiments=EXPERIMENT_ORDER
        )
        self.assertEqual(report["status"], "OK")
        self.assertEqual(report["split_counts"], {"train": 3, "val": 3, "test": 3})

        for exp in EXPERIMENT_ORDER:
            X, y, ids = build_rf_dataset(
                self.ds_root,
                experiment=exp,
                split="train",
                n_road=40,
                n_background=120,
                random_state=42,
                preprocessed_paths=self.pre_paths,
                verbose=False,
            )
            expected_cols = len(EXPERIMENT_FEATURE_NAMES[exp])
            self.assertEqual(X.shape[1], expected_cols, f"Colunas incorretas em {exp}")
            self.assertEqual(X.dtype, np.float32)
            self.assertEqual(y.dtype, np.uint8)
            self.assertEqual(len(ids), len(y))
            self.assertTrue(np.isfinite(X).all())

    def test_batched_inference_equivalence_and_multithreshold(self):
        exp = "E7"  # Bilateral + Sobel (6 features)
        X_tr, y_tr, _ = build_or_load_cached_dataset(
            self.ds_root,
            experiment=exp,
            split="train",
            cache_dir=self.tmp / "cache_test",
            n_road=60,
            n_background=180,
            random_state=42,
            preprocessed_paths=self.pre_paths,
            verbose=False,
        )
        # Re-leitura do cache deve ser idêntica
        X_tr2, y_tr2, _ = build_or_load_cached_dataset(
            self.ds_root,
            experiment=exp,
            split="train",
            cache_dir=self.tmp / "cache_test",
            n_road=60,
            n_background=180,
            random_state=42,
            preprocessed_paths=self.pre_paths,
            verbose=False,
        )
        np.testing.assert_array_equal(X_tr, X_tr2)
        np.testing.assert_array_equal(y_tr, y_tr2)

        model = create_rf_model(
            {"n_estimators": 20, "max_depth": 8, "min_samples_leaf": 1, "random_state": 42},
            backend="cpu",
        )
        model.fit(X_tr, y_tr, feature_names=EXPERIMENT_FEATURE_NAMES[exp])

        # Equivalência entre inferência em lote pequeno e imagem inteira
        pre_idx = load_experiment_preprocessed(exp, split="val", preprocessed_paths=self.pre_paths)
        sample_img = self.ds_root / "tiff" / "val" / "val_img_00.tiff"
        prob_batched, _ = predict_full_image_proba(
            model, sample_img, experiment=exp, preprocessed_index=pre_idx, batch_size=77
        )
        prob_full, _ = predict_full_image_proba(
            model, sample_img, experiment=exp, preprocessed_index=pre_idx, batch_size=32 * 32
        )
        np.testing.assert_allclose(prob_batched, prob_full, rtol=0, atol=1e-6)

        # Avaliação multi-limiar em passada única vs. limiar isolado
        multi = evaluate_full_split(
            model,
            self.ds_root,
            experiment=exp,
            split="val",
            thresholds=(0.30, 0.50, 0.70),
            batch_size=200,
            preprocessed_paths=self.pre_paths,
            verbose=False,
        )
        single = evaluate_full_split(
            model,
            self.ds_root,
            experiment=exp,
            split="val",
            thresholds=(0.50,),
            batch_size=1024,
            preprocessed_paths=self.pre_paths,
            verbose=False,
        )
        multi_050 = [r for r in multi["threshold_summary"] if r["threshold"] == 0.50][0]
        single_050 = single["threshold_summary"][0]
        self.assertAlmostEqual(multi_050["f1"], single_050["f1"], places=7)
        self.assertAlmostEqual(multi_050["iou"], single_050["iou"], places=7)

        # Importância de features (MDI + Permutation) e persistência
        X_val_s, y_val_s, _ = build_rf_dataset(
            self.ds_root,
            experiment=exp,
            split="val",
            n_road=40,
            n_background=120,
            random_state=42,
            preprocessed_paths=self.pre_paths,
            verbose=False,
        )
        sampled_m = evaluate_sampled_split(model, X_val_s, y_val_s, threshold=0.50)
        self.assertGreater(sampled_m["f1"], 0.8)

        imps = model.compute_feature_importances(
            feature_names=EXPERIMENT_FEATURE_NAMES[exp],
            X_val=X_val_s,
            y_val=y_val_s,
            n_repeats=2,
            random_state=42,
        )
        self.assertEqual(len(imps), 6)
        self.assertIsNotNone(imps[0]["mdi_importance"])
        self.assertIsNotNone(imps[0]["perm_f1_drop_mean"])

        saved_path = self.tmp / "model_e7.joblib"
        model.save(saved_path)
        reloaded = RFModelWrapper.load(saved_path)
        np.testing.assert_allclose(
            model.predict_road_proba(X_val_s),
            reloaded.predict_road_proba(X_val_s),
            rtol=0,
            atol=1e-6,
        )

        sel = select_best_threshold(multi["threshold_summary"], metric="f1")
        self.assertIn(sel["best_threshold"], (0.30, 0.50, 0.70))

    def test_cli_end_to_end_stages(self):
        res_dir = self.tmp / "cli_results"
        common = [
            "--dataset-path", str(self.ds_root),
            "--output-folder", str(self.out_root),
            "--results-dir", str(res_dir),
            "--experiments", "E1", "E2", "E6",
            "--backend", "cpu",
            "--n-road", "40",
            "--n-background", "120",
            "--n-estimators", "15",
            "--max-depth", "8",
            "--batch-size", "256",
            "--perm-repeats", "2",
        ]

        cli_main(["--stage", "verify", *common])
        cli_main(["--stage", "compare_val", *common])
        cli_main(["--stage", "eval_test", *common])
        cli_main(["--stage", "report", *common])
        cli_main([
            "--stage", "export_colab",
            "--export-colab-dir", str(self.tmp / "colab_bundle"),
            "--include-val-test-files",
            *common,
        ])

        self.assertTrue((res_dir / "integrity_check.json").is_file())
        self.assertTrue((res_dir / "summary_val.csv").is_file())
        self.assertTrue((res_dir / "summary_test.csv").is_file())
        self.assertTrue((res_dir / "REPORT.md").is_file())
        self.assertTrue((res_dir / "figures" / "comparison_f1_iou_test.png").is_file())
        self.assertTrue((res_dir / "figures" / "descriptive_uncertainty_test.png").is_file())
        self.assertTrue((res_dir / "figures" / "descriptive_uncertainty_val.png").is_file())
        self.assertTrue((res_dir / "figures" / "threshold_curves_val.png").is_file())
        self.assertTrue((res_dir / "figures" / "feature_importances.png").is_file())
        for exp_dir_name in ("E1", "E2", "E6"):
            exp_qual = res_dir / "figures" / "qualitative_test" / exp_dir_name
            self.assertTrue(exp_qual.is_dir())
            self.assertEqual(len(list(exp_qual.glob("*.png"))), 3)
        self.assertTrue((res_dir / "per_image" / "E1_test_descriptive.csv").is_file())
        self.assertTrue((self.tmp / "colab_bundle" / "sampled_cache").is_dir())
        self.assertTrue((self.tmp / "colab_bundle" / "output" / "Sobel" / "val").is_dir())

        val_df = pd.read_csv(res_dir / "summary_val.csv")
        test_df = pd.read_csv(res_dir / "summary_test.csv")
        self.assertEqual(set(val_df["experiment"]), {"E1", "E2", "E6"})
        self.assertEqual(set(test_df["experiment"]), {"E1", "E2", "E6"})
        for col in ("pred_entropy_mean", "pred_entropy_road_mean", "pred_entropy_bg_mean", "prob_skewness", "prob_excess_kurtosis"):
            self.assertIn(col, val_df.columns)
            self.assertIn(col, test_df.columns)

    def test_descriptive_prob_stats_and_moments_accumulator(self):
        # Entropia binária: H(0)=0, H(1)=0, H(0.5)=1
        ent = binary_prediction_entropy(np.array([0.0, 0.5, 1.0]))
        np.testing.assert_allclose(ent, [0.0, 1.0, 0.0], atol=1e-12)

        rng = np.random.default_rng(7)
        p1 = rng.beta(0.5, 4.0, size=(20, 20)).astype(np.float32)
        p2 = rng.beta(0.8, 3.0, size=(30, 25)).astype(np.float32)
        g1 = (rng.random((20, 20)) < 0.1).astype(np.uint8)
        g2 = (rng.random((30, 25)) < 0.15).astype(np.uint8)

        acc = ProbMomentsAccumulator()
        acc.update(p1, g1)
        acc.update(p2, g2)
        got = acc.finalize()

        p_all = np.concatenate([p1.ravel(), p2.ravel()])
        g_all = np.concatenate([g1.ravel(), g2.ravel()])
        expected = descriptive_prob_stats(p_all, g_all)

        for k in (
            "prob_mean",
            "prob_std",
            "prob_skewness",
            "prob_excess_kurtosis",
            "pred_entropy_mean",
            "pred_entropy_road_mean",
            "pred_entropy_bg_mean",
        ):
            self.assertAlmostEqual(got[k], expected[k], places=9, msg=f"Divergência em {k}")

        # Distribuição assimétrica positiva (estrada minoritária) tem skewness > 0
        self.assertGreater(got["prob_skewness"], 0.0)

    def test_colab_notebook_structure_and_python_syntax(self):
        nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
        nb_names = ["Random_Forest_Experimentos_Colab.ipynb"]
        if (nb_dir / "Random_Forest_Experimentos_Colab_v2.ipynb").is_file():
            nb_names.append("Random_Forest_Experimentos_Colab_v2.ipynb")
        for nb_name in nb_names:
            nb_path = nb_dir / nb_name
            self.assertTrue(nb_path.is_file(), f"Notebook não encontrado: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 15)
            self.assertEqual(nb["metadata"].get("accelerator"), "GPU")

            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
            self.assertGreaterEqual(len(code_cells), 10)
            self.assertGreaterEqual(len(md_cells), 8)

            for idx, cell in enumerate(code_cells):
                src = "".join(cell["source"])
                non_magic = "\n".join(
                    line if not line.lstrip().startswith(("!", "%")) else "pass"
                    for line in src.splitlines()
                )
                ast.parse(non_magic, filename=f"{nb_name}_cell_{idx}")

            full_text = "\n".join("".join(c["source"]) for c in nb["cells"])
            self.assertIn("drive_full", full_text)
            self.assertIn("Bilateral_d1_0_r20", full_text)
            self.assertIn("cuml", full_text)
            self.assertIn("binary_prediction_entropy", full_text)
            self.assertIn("ProbMomentsAccumulator", full_text)
            self.assertIn("merge_and_save_csv", full_text)
            self.assertIn("merge_and_save_json_dict", full_text)

    def test_incremental_merge_preserves_previous_experiments(self):
        from src.model.reporting import merge_and_save_dataframe, merge_and_save_json_dict

        csv_path = self.tmp / "summary_val.csv"
        df1 = pd.DataFrame([{"experiment": "E1", "f1": 0.36}, {"experiment": "E2", "f1": 0.38}])
        merge_and_save_dataframe(df1, csv_path, key_columns="experiment")

        df2 = pd.DataFrame([{"experiment": "E4", "f1": 0.379}, {"experiment": "E3", "f1": 0.380}])
        merged = merge_and_save_dataframe(df2, csv_path, key_columns="experiment")
        self.assertEqual(merged["experiment"].tolist(), ["E1", "E2", "E3", "E4"])

        # Reexecutar E2 deve atualizar o valor sem duplicar nem apagar E1, E3, E4
        df3 = pd.DataFrame([{"experiment": "E2", "f1": 0.41}])
        merged2 = merge_and_save_dataframe(df3, csv_path, key_columns="experiment")
        self.assertEqual(merged2["experiment"].tolist(), ["E1", "E2", "E3", "E4"])
        e2_f1 = merged2.loc[merged2["experiment"] == "E2", "f1"].iloc[0]
        self.assertAlmostEqual(e2_f1, 0.41)

        # Teste com chave composta (tuning_val.csv)
        tune_path = self.tmp / "tuning_val.csv"
        merge_and_save_dataframe(
            pd.DataFrame([
                {"experiment": "E1", "config_name": "cfg_a", "f1": 0.37},
                {"experiment": "E2", "config_name": "cfg_a", "f1": 0.39},
            ]),
            tune_path,
            key_columns=("experiment", "config_name"),
        )
        tune_merged = merge_and_save_dataframe(
            pd.DataFrame([
                {"experiment": "E3", "config_name": "cfg_a", "f1": 0.385},
                {"experiment": "E2", "config_name": "cfg_a", "f1": 0.40},
            ]),
            tune_path,
            key_columns=("experiment", "config_name"),
        )
        self.assertEqual(len(tune_merged), 3)
        self.assertEqual(tune_merged["experiment"].tolist(), ["E1", "E2", "E3"])
        self.assertAlmostEqual(
            tune_merged.loc[tune_merged["experiment"] == "E2", "f1"].iloc[0], 0.40
        )

        # Teste com JSON de melhores configs (tuned_best_configs.json)
        json_path = self.tmp / "tuned_best_configs.json"
        merge_and_save_json_dict({"E2": {"val_f1": 0.39}}, json_path)
        merged_json = merge_and_save_json_dict({"E1": {"val_f1": 0.37}, "E4": {"val_f1": 0.38}}, json_path)
        self.assertEqual(list(merged_json.keys()), ["E1", "E2", "E4"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
