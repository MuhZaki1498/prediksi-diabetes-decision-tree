# ===== SEL COLAB: jalankan SETELAH sel 4.4 pada notebook Part 2 =====
# Mengekspor Decision Tree terbaik ke model_tree.pth (+ model_tree.json sebagai cadangan)
import json, torch
from google.colab import files

pipe_best = best['Decision Tree'].best_estimator_          # Pipeline: imputer + tree
tree      = pipe_best.named_steps['model']
imputer   = pipe_best.named_steps['imputer']
t         = tree.tree_

val = t.value[:, 0, :]
val = val / val.sum(axis=1, keepdims=True)                 # proporsi kelas per simpul

te = metrics(pipe_best, X_test, y_test)                    # fungsi metrics dari Part 2
artifact = {
    'feature_names'   : list(feat_cols),
    'medians'         : [float(x) for x in imputer.statistics_],
    'children_left'   : t.children_left.tolist(),
    'children_right'  : t.children_right.tolist(),
    'feature'         : t.feature.tolist(),
    'threshold'       : t.threshold.tolist(),
    'value'           : val.tolist(),                      # [P(Tidak), P(Diabetes)]
    'class_names'     : ['Tidak Diabetes', 'Diabetes'],
    'importances'     : [float(x) for x in tree.feature_importances_],
    'params'          : {k.replace('model__', ''): v for k, v in best['Decision Tree'].best_params_.items()},
    'metrics_test'    : {k: round(float(v), 4) for k, v in te.items()},
}

torch.save(artifact, 'model_tree.pth')                     # format .pth sesuai tugas
with open('model_tree.json', 'w') as f:
    json.dump(artifact, f)

files.download('model_tree.pth')                           # <- SCREENSHOT bagian ini
files.download('model_tree.json')
