# Quickstart: verificar la funcionalidad 001

Prerrequisitos: entorno instalado (`docs/04_ejecucion.md`), desde la raíz del repositorio.

## 1. Pruebas automáticas

```bash
pytest tests/test_data.py tests/test_validation.py tests/eda -q
```

Esperado: todas pasan. Cubren SC-001 (errores sembrados), SC-003 (numeración y leyendas),
SC-005 (determinismo) y SC-006 (dataset parcial).

## 2. Validación con datos sintéticos

```bash
tomate synthetic
tomate validate --config configs/synthetic.yaml
```

Esperado: código de salida 0; `outputs/synthetic/dataset/validacion.md` y `.pdf` con 0 errores,
muestras útiles > 0.

## 3. Anexo A sobre datos sintéticos

```bash
tomate eda --config configs/synthetic.yaml --dataset losbetos
```

Esperado: `outputs/synthetic/eda/losbetos_<fecha>/anexo.md` y `anexo.pdf`, con las secciones A.1–A.10
de [contracts/eda-outputs.md](contracts/eda-outputs.md). Abrir el PDF y revisar que las tildes y
los símbolos (κ, Δ, ±, a\*/b\*) se ven bien. Tiempo < 10 min.

## 4. Seguimiento parcial (US3)

```bash
tomate eda --config configs/synthetic.yaml --dataset losbetos --set run_name=synthetic_parcial \
    paths.manifest=data/synthetic/manifest_parcial.csv
```

(`manifest_parcial.csv` = las filas de los primeros 5 días; lo genera el test o se filtra a mano.)
Esperado: se genera sin error; A.1 muestra la fecha de corte y el avance frente a la meta.

## 5. Anexo B

```bash
tomate download-public          # o copiar un dataset a data/public/<nombre>/ con su source.json
tomate eda --dataset public
```

Esperado: `outputs/los_betos/eda/publicos_<fecha>/anexo.{md,pdf}`; si aún no hay dataset de Los
Betos, B.7 indica que la comparación se omite.

## 6. Determinismo (SC-005)

Ejecutar el paso 3 dos veces y comparar: `diff` de los dos `resumen.json` sin diferencias.
