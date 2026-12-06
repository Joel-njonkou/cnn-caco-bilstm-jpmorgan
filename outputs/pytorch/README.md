# Modèle BiLSTM JPM PyTorch, 20 séances

Avec la classe définie dans les premières cellules, on charge les poids ainsi :

```python
# BiLSTMJPM est définie dans les premières cellules, plus haut
from safetensors.torch import load_model
modele = BiLSTMJPM("bi_empilee")
load_model(modele, "outputs/pytorch/model.safetensors")
modele.eval()
```

Entrée : tenseur float32 `(batch, 60, 20)` dans l'ordre de `config.json`,
préalablement passé par le scaler sauvegardé du pipeline commun
(`outputs/pytorch/scaler.joblib`). Sortie : 20 rendements log mis à
l'échelle ; multiplier par `vol_20` du dernier jour puis par `echelle_cible`,
cumuler, puis `P0 * exp(cumul)`.
