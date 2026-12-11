# ENERGY HOME ANALYTICS – U6

## Archivos
- `app.py`: aplicación Streamlit.
- `requirements.txt`: dependencias.
- `dataset_consumo_energetico_hogares.csv`: dataset del proyecto.

## Ejecutar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en Streamlit Community Cloud
1. Sube estos tres archivos a un repositorio de GitHub.
2. Entra a https://share.streamlit.io/ e inicia sesión con GitHub.
3. Selecciona **Create app**.
4. Elige tu repositorio, la rama `main` y el archivo principal `app.py`.
5. Presiona **Deploy**.

El dashboard también permite cargar el CSV desde el panel lateral. El conjunto de datos es sintético y los costos son estimaciones académicas, no tarifas oficiales de CFE.
