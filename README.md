# clustering-demos

Code that generates every figure in my TUM _Data Mining_ seminar talk
**"Clustering: K-means & Hierarchical"** (paper: _Clustering Algorithms:
Foundations, Comparisons and Practical Guidance_).

Everything is library-based (scikit-learn + scipy), deterministic (fixed seeds),
and reproducible from a single command.

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python generate_all.py        # writes all PNGs into figures/
```

Run a single figure instead:

```bash
python scripts/05_lloyd_animation.py
```

## What's here

| file                                 | figure(s)                     | shown for                                                |
| ------------------------------------ | ----------------------------- | -------------------------------------------------------- |
| `01_intro_before_after.py`           | `intro_before_after.png`      | what clustering does (raw -> grouped)                    |
| `02_no_single_answer.py`             | `no_single_answer.png`        | same data, many valid groupings (no single right answer) |
| `03_distance_voronoi.py`             | `distance_voronoi.png`        | nearest-centroid -> straight boundaries                  |
| `04_kmeans_objective.py`             | `kmeans_objective.png`        | the WCSS objective, drawn                                |
| `05_lloyd_animation.py`              | `lloyd_00.png …`              | Lloyd's algorithm step by step                           |
| `06_init_random_vs_kpp.py`           | `init_random_vs_kpp.png`      | why initialisation / k-means++ matters                   |
| `07_choose_k_elbow_silhouette.py`    | `choose_k.png`                | picking K: elbow + silhouette                            |
| `08_kmeans_success_vs_moons.py`      | `kmeans_success_vs_moons.png` | K-means on blobs vs two moons                            |
| `09_agglo_merge_animation.py`        | `merge_00.png …`              | agglomerative merging step by step                       |
| `10_dendrogram_cut.py`               | `dendrogram_cut.png`          | the dendrogram + the cut                                 |
| `11_linkage_comparison.py`           | `linkage_comparison.png`      | single / complete / average / Ward                       |
| `12_compare_kmeans_vs_hier.py`       | `compare_kmeans_vs_hier.png`  | K-means vs hierarchical, same data                       |
| `13_realworld_image_quantization.py` | `image_quantization.png`      | K-means colour quantization                              |
| `14_realworld_gene_heatmap.py`       | `gene_heatmap.png`            | clustered expression heatmap                             |
| `15_silhouette.py`                   | `silhouette.png`              | silhouette analysis                                      |

Shared helpers: `style.py` (palette + save helper), `datasets.py` (seeded toy data).
