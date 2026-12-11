# AgroInsight â€” Proyecto integrador

## Archivos
- `app.py`: aplicaciÃ³n Streamlit con simulaciÃ³n DuckDB, anÃ¡lisis OLS, prueba t y cuatro grÃ¡ficas.
- `requirements.txt`: dependencias.
- `INFORME_TECNICO.docx`: informe tÃ©cnico editable.
- `README.md`: instrucciones.

## Ejecutar localmente
1. Instalar Python 3.10 o superior.
2. Crear un entorno virtual (recomendado).
3. Instalar dependencias:
   `pip install -r requirements.txt`
4. Ejecutar:
   `streamlit run app.py`

## Publicar en Streamlit Community Cloud
1. Crear un repositorio pÃºblico o privado en GitHub.
2. Subir `app.py` y `requirements.txt` a la raÃ­z del repositorio.
3. Entrar a https://share.streamlit.io/ e iniciar sesiÃ³n con GitHub.
4. Seleccionar **Create app**, elegir repositorio, rama y archivo principal `app.py`.
5. Pulsar **Deploy** y esperar a que termine la instalaciÃ³n.
6. Abrir la URL generada y comprobar filtros, grÃ¡ficas y descarga CSV.
7. Copiar la URL pÃºblica final en la portada del informe y en la entrega escolar.

## Consideraciones estadÃ­sticas
La hipÃ³tesis direccional se implementa como H1: media(B) > media(A), mediante prueba t de Student independiente unilateral con varianzas iguales. El intervalo de confianza reportado es bilateral al 95% para B âˆ’ A.

La guÃ­a pide temperatura en la matriz de correlaciÃ³n, pero no la incluye en el esquema mÃ­nimo de la tabla. Se agrega `temperatura_c` como variable complementaria simulada y se deja fuera del modelo OLS principal, que conserva riego y fertilizante como predictores.

Los datos son sintÃ©ticos, no observaciones agronÃ³micas reales. No deben usarse para decisiones productivas reales.
