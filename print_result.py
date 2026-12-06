import sys
import requests

requestURL = "https://www.ebi.ac.uk/proteins/api/variation?offset=0&size=100&accession=P23945"
# Si buscas una proteína concreta, añade el accession:
# requestURL = "https://www.ebi.ac.uk/proteins/api/variation/P23945"

r = requests.get(requestURL, headers={"Accept": "application/json"})

if not r.ok:
    r.raise_for_status()
    sys.exit()

data = r.json()

# Si la consulta devuelve una lista de entradas o un único objeto
entries = data if isinstance(data, list) else [data]

all_evidences = []

for entry in entries:
    for feature in entry.get("features", []):
        # 1. Evidencias directas de la variante (si existen en ese nivel)
        if "evidences" in feature:
            all_evidences.extend(feature["evidences"])
            
        # 2. Evidencias anidadas dentro de 'association' (las de tu captura)
        for assoc in feature.get("association", []):
            if "evidences" in assoc:
                all_evidences.extend(assoc["evidences"])

# Mostrar el resultado limpio con solo las evidencias
import json
print(json.dumps(all_evidences, indent=2))