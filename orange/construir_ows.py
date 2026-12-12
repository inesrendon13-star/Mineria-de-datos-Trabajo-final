"""
Construye el flujo de Orange (flujo_tristeza.ows) y exporta el diagrama de nodos en alta
resolución (figs/orange_flujo.png). Ejecutar desde la raíz: python orange/construir_ows.py
"""
import os

# Plataforma gráfica normal (no se muestra ninguna ventana): necesaria para las fuentes

from AnyQt.QtCore import QRectF, Qt  # noqa: E402
from AnyQt.QtGui import QImage, QPainter  # noqa: E402
from AnyQt.QtWidgets import QApplication  # noqa: E402

app = QApplication([])

from Orange.canvas import config  # noqa: E402
from orangecanvas.canvas.scene import CanvasScene  # noqa: E402
from orangecanvas.registry import WidgetRegistry  # noqa: E402
from orangecanvas.scheme import Scheme, SchemeLink, SchemeNode  # noqa: E402
from orangecanvas.scheme.readwrite import scheme_to_ows_stream  # noqa: E402
from orangewidget.utils.filedialogs import RecentPath  # noqa: E402

OWS = "orange/flujo_tristeza.ows"
PNG = "figs/orange_flujo.png"
CSV_ABS = os.path.abspath("data/processed/yrbs_2025_orange.csv")

cfg = config.Config()
reg = WidgetRegistry()
cfg.widget_discovery(reg).run(cfg.widgets_entry_points())

scheme = Scheme(title="Tristeza persistente — YRBS 2025 (Equipo 3)",
                description="File -> Select Columns -> Impute -> Preprocess -> modelos -> "
                            "Test & Score (k=10) -> Confusion Matrix / ROC; Tree Viewer; Save Model")


def nodo(qname, titulo, x, y, props=None):
    n = SchemeNode(reg.widget(qname), title=titulo, position=(x, y),
                   properties=props or {})
    scheme.add_node(n)
    return n


def enlace(a, salida, b, entrada):
    scheme.add_link(SchemeLink(a, a.output_channel(salida), b, b.input_channel(entrada)))


W = "Orange.widgets."
archivo = nodo(W + "data.owfile.OWFile", "File (yrbs_2025_orange.csv)", 0, 200, {
    "recent_paths": [RecentPath(CSV_ABS, "basedir", "../data/processed/yrbs_2025_orange.csv")],
})
columnas = nodo(W + "data.owselectcolumns.OWSelectAttributes", "Select Columns (sin edad)", 160, 200)
imputar = nodo(W + "data.owimpute.OWImpute", "Impute", 320, 200)
prep = nodo(W + "data.owpreprocess.OWPreprocess", "Preprocess (Normalize)", 480, 200)
lr = nodo(W + "model.owlogisticregression.OWLogisticRegression", "Logistic Regression", 680, 20)
arbol = nodo(W + "model.owtree.OWTreeLearner", "Tree", 680, 140, {
    "limit_depth": True, "max_depth": 5, "limit_min_leaf": True, "min_leaf": 50,
    "limit_min_internal": True, "min_internal": 100,
})
rf = nodo(W + "model.owrandomforest.OWRandomForest", "Random Forest", 680, 260, {
    "n_estimators": 300, "use_random_state": True,
})
nb = nodo(W + "model.ownaivebayes.OWNaiveBayes", "Naive Bayes", 680, 380)
test = nodo(W + "evaluate.owtestandscore.OWTestAndScore", "Test & Score (k=10)", 900, 200, {
    "resampling": 0, "n_folds": 3, "cv_stratified": True,
})
matriz = nodo(W + "evaluate.owconfusionmatrix.OWConfusionMatrix", "Confusion Matrix", 1100, 140)
roc = nodo(W + "evaluate.owrocanalysis.OWROCAnalysis", "ROC Analysis", 1100, 270)
visor = nodo(W + "visualize.owtreeviewer.OWTreeGraph", "Tree Viewer", 900, 400)
guardar = nodo(W + "model.owsavemodel.OWSaveModel", "Save Model (.pkcls)", 900, 0)

enlace(archivo, "Data", columnas, "Data")
enlace(columnas, "Data", imputar, "Data")
enlace(imputar, "Data", prep, "Data")
enlace(prep, "Preprocessed Data", test, "Data")
for m in (lr, arbol, rf, nb):
    enlace(prep, "Preprocessed Data", m, "Data")
    enlace(m, "Learner", test, "Learner")
enlace(test, "Evaluation Results", matriz, "Evaluation Results")
enlace(test, "Evaluation Results", roc, "Evaluation Results")
enlace(arbol, "Model", visor, "Tree")
enlace(lr, "Model", guardar, "Model")

with open(OWS, "wb") as f:
    scheme_to_ows_stream(scheme, f, pretty=True, pickle_fallback=True)
print(f"Flujo guardado en {OWS}")

# --- Render del lienzo ------------------------------------------------------------
escena = CanvasScene()
escena.set_registry(reg)
escena.set_scheme(scheme)
escena.clearSelection()
for item in escena.selectedItems():
    item.setSelected(False)
rect = escena.itemsBoundingRect().adjusted(-40, -40, 40, 40)
escala = 3
img = QImage(int(rect.width() * escala), int(rect.height() * escala), QImage.Format_ARGB32)
img.fill(Qt.white)
p = QPainter(img)
p.setRenderHint(QPainter.Antialiasing)
p.setRenderHint(QPainter.TextAntialiasing)
escena.render(p, QRectF(0, 0, img.width(), img.height()), rect)
p.end()
img.save(PNG)
print(f"Diagrama guardado en {PNG} ({img.width()}x{img.height()} px)")
