# Predicción temprana de migraciones entre segmentos de clientes financieros mediante trayectorias de pertenencia y Reactive GRASP

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2%2B-EE4C2C)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn)](https://scikit-learn.org/)
[![Licencia del código](https://img.shields.io/badge/C%C3%B3digo-MIT-green)](LICENSE)
[![Estado](https://img.shields.io/badge/Estado-Protocolo%20de%20tesis%2C%20sin%20resultados-orange)](#estado-y-resultados)

Código y protocolo de evaluación de la tesis:

> **Manuel Herencia Mondragón**, *Predicción temprana de migraciones entre segmentos de clientes financieros mediante trayectorias de pertenencia y Reactive GRASP*. Tesis de Maestría en Ingeniería de Sistemas e Informática, mención en Inteligencia Artificial, 2026.
>
> Asesor: Dr. Luis Antonio Bravo Roldan. Facultad de Ingeniería de Sistemas e Informática, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú.

> ⚠️ **Alcance.** Este repositorio publica el protocolo y el código **antes** de ejecutar los experimentos. Todavía no hay resultados. Migrar significa cambiar de segmento; no equivale a fuga, impago ni pérdida de valor.

---

## Contenido

- [Resumen](#resumen)
- [Arquitectura](#arquitectura)
- [Datos](#datos)
- [Configuraciones comparadas](#configuraciones-comparadas)
- [Protocolo de evaluación](#protocolo-de-evaluación)
- [Estado y resultados](#estado-y-resultados)
- [Instalación](#instalación)
- [Uso](#uso)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Ética y limitaciones](#ética-y-limitaciones)
- [Licencia](#licencia)
- [Cómo citar](#cómo-citar)

---

## Resumen

La segmentación de un banco es una foto: dice dónde está el cliente hoy, no hacia dónde va. Esta tesis evalúa si la **evolución mensual de las probabilidades de pertenencia** a cada segmento permite anticipar, con uno, dos y tres meses, qué clientes cambiarán de segmento.

| Fase | Tarea | Método | Episodio |
|---|---|---|---|
| **F1** | Panel cliente-mes y auditoría | Muestreo por clientes, huella SHA-256 | E1 |
| **F2** | Segmentación de referencia | PCA + GMM congelado; K por BIC; ARI | E1 |
| **F3** | Trayectorias y etiquetas | Margen, pendiente, volatilidad, entropía | E2 |
| **F4** | Selección y entrenamiento | Reactive GRASP + XGBoost; líneas base de Markov | E2 |
| **F5** | Evaluación única en prueba | AP, lift@k, bootstrap por clientes, reglas de decisión | E3 |
| **F6** | Sensibilidad y explicabilidad | K ± 1, L, regla de migración, SHAP | E4 |

### Aporte esperado

1. Convertir la trayectoria de probabilidades de cada cliente en variables explícitas.
2. Evaluar directamente el cambio de segmento, con validación temporal.
3. Separar cuánto aportan las trayectorias y cuánto la selección con Reactive GRASP.

Los modelos latentes de Markov ya estiman el segmento futuro (Paas et al., 2007; Bassi, 2015). Por eso uno de ellos es aquí una línea base.

---

## Arquitectura

![Flujo del artefacto](figures/F2_flujo_del_artefacto.png)

Función de mérito de los selectores, calculada solo en validación:

```
F(S) = AP_val(S) − λ · |S| / p
```

En GRASP, α regula cuánto azar admite la construcción de cada solución. Reactive GRASP no lo fija: actualiza la probabilidad de cada α según la calidad media de las soluciones que produjo.

---

## Datos

**Santander Product Recommendation** (Kaggle, 2016): 17 cortes mensuales, de enero de 2015 a mayo de 2016, con unos 13,6 millones de filas, 24 atributos y 24 indicadores de tenencia de productos. Estas cifras se verificarán en la auditoría E1. El archivo no se redistribuye; vea [data/README.md](data/README.md).

![Esquema temporal](figures/F1_esquema_temporal.png)

La partición es indicativa y se confirmará tras la auditoría E1. Deja 3 meses entre bloques, de modo que ninguna etiqueta de un bloque se conoce después del primer origen del siguiente.

---

## Configuraciones comparadas

| Config. | Variables | Selección | Para qué sirve |
|---|---|---|---|
| **LB1** | Segmento actual | — | Matriz de transición de Markov |
| **LB2** | Historia de productos | — | Modelo latente de Markov |
| **M0** | A0: atributos del mes | Ninguna | Línea base |
| **M1** | A1: A0 + probabilidades del mes | Ninguna | Referencia de HE1 |
| **M2** | A2: A1 + trayectorias | Ninguna | Aporte de las trayectorias |
| **M3** | A2 | Filtro (información mutua) | Selector clásico |
| **M4** | A2 | Búsqueda aleatoria | Control de la heurística |
| **M5** | A2 | GRASP con α fijo | Control del efecto reactivo |
| **M6** | A2 | **Reactive GRASP** | **Modelo propuesto** |

M3–M6 tienen el mismo presupuesto de evaluaciones del clasificador. El filtro puede usar menos, porque evalúa como máximo un subconjunto por tamaño.

---

## Protocolo de evaluación

| Código | Comparación | Umbral |
|---|---|---|
| **PD1** | Panel y GMM | 0 violaciones temporales; ARI medio ≥ 0,80 |
| **HE1 / R1** | M2 − M1 | Límite inferior del IC 95 % de ΔAP > 0 en h = 1 |
| **HE2 / R2** | M6 − M2 | \|S\| ≤ 0,5·p y límite inferior de ΔAP > −0,01 |
| **HE3** | M6 − M5 | Mediana de ΔF > 0; p < 0,05 con Holm; r ≥ 0,3 |
| **R3** | M6 | lift@k ≥ 2 con k = 5 % de los clientes elegibles |
| **Complementario** | M6 − LB2 | Límite inferior del IC 95 % de ΔAP > 0 en h = 1 |

El código aplica estas salvaguardas:

- **Fuga de información:** se detiene si los periodos se solapan o si una etiqueta cruza de un bloque a otro.
- **Configuraciones congeladas:** la fase 4 guarda la huella SHA-256 de cada modelo, y la fase 5 no evalúa si algo cambió.
- **Prueba de un solo uso:** la fase 5 se niega a ejecutarse dos veces en la misma carpeta.

**Pendiente de implementar** respecto del plan de análisis de la tesis: pruebas de robustez (t corregida de Nadeau y Bengio, prueba bayesiana con ROPE), comparaciones post hoc tras Friedman, d_z y δ de Cliff, y la variante de migración persistente basada en un margen mínimo.

La matriz completa está en [docs/matriz_consistencia.md](docs/matriz_consistencia.md).

---

## Estado y resultados

| Etapa | Estado |
|---|---|
| Planteamiento, antecedentes y metodología | ✅ Concluidos |
| Código de las fases F1–F6, probado con datos sintéticos | ✅ Disponible |
| E1: auditoría del conjunto real | ⏳ Pendiente |
| E2: ajuste en validación | ⏳ Pendiente |
| E3: evaluación en prueba | ⏳ Pendiente |
| E4: sensibilidad y SHAP | ⏳ Pendiente |

**No se reportan resultados.** Las tablas se publicarán al terminar E3, incluidos los resultados desfavorables al modelo propuesto.

---

## Instalación

Requiere Python 3.10 o superior. No necesita GPU.

```bash
git clone https://github.com/mhmondragon-coder/Migracion-Segmentos-Financieros-Trayectorias-Reactive-GRASP.git
cd Migracion-Segmentos-Financieros-Trayectorias-Reactive-GRASP
bash librerias.sh
source .venv/bin/activate
python3 -m pytest -q tests
```

En Windows, ejecute los comandos `bash` desde WSL o Google Colab.

---

## Uso

### 1. Prueba rápida con datos sintéticos

```bash
bash run_demo.sh
```

Tarda un par de minutos y comprueba que todo funcione. Sus números **no son resultados de la tesis**.

### 2. Ejecución con los datos reales

Coloque `train_ver2.csv` en `data/` y ejecute las fases en orden:

```bash
python3 phase1_panel_audit.py          --out results/run
python3 phase2_gmm_reference.py        --out results/run   # revise aquí ARI y tasa de migración
python3 phase3_trajectories.py         --out results/run
python3 phase4_selection_training.py   --out results/run   # la fase más larga
python3 phase5_evaluation.py           --out results/run   # una sola vez
python3 phase6_sensitivity.py          --out results/run
```

Tiempo aproximado con 2 núcleos y la configuración por defecto: 4 a 5 horas la fase 4, y cerca de un día la fase 6, que repite las fases 2 a 5 en cinco escenarios. Es una estimación a partir del tiempo de un ajuste con datos artificiales.

Los parámetros están en [config.yaml](config.yaml). Por defecto se usa una muestra de 100 000 clientes; con `sample_clients: 0` se usan todos.

### 3. Ver los resultados en la terminal

```bash
bash csvreporte.sh results/run/e3_metricas.csv modelo h n_vars ap lift_k
```

---

## Estructura del repositorio

```
.
├── phase1_panel_audit.py          # F1: panel cliente-mes y auditoría
├── phase2_gmm_reference.py        # F2: GMM congelado, ARI y tasa de migración
├── phase3_trajectories.py         # F3: variables A0, A1, A2 y etiquetas
├── phase4_selection_training.py   # F4: M0–M6, LB1 y LB2
├── phase5_evaluation.py           # F5: prueba, IC y reglas de decisión
├── phase6_sensitivity.py          # F6: sensibilidad y SHAP
├── reactive_grasp.py              # Filtro, aleatoria, GRASP y Reactive GRASP
├── markov_baselines.py            # Matriz de transición y modelo latente
├── common.py                      # Utilidades y controles temporales
├── make_synthetic.py              # Datos sintéticos para pruebas
├── run_demo.sh                    # Prueba de extremo a extremo
├── csvreporte.sh                  # Visor de CSV
├── librerias.sh                   # Instalador de dependencias
├── config.yaml                    # Parámetros del protocolo
├── docs/                          # Matriz de consistencia
├── figures/                       # Figuras y su código
├── tests/                         # Pruebas automáticas
├── data/  results/                # Datos y salidas (no se suben)
├── ATTRIBUTION.md  CITATION.cff  LICENSE
└── README.md
```

---

## Ética y limitaciones

- Se usan datos públicos y anonimizados. No se intentará reidentificar a nadie.
- El conjunto no representa la cartera real de Santander España y cubre solo 2015–2016.
- La separación temporal deja pocos orígenes de prueba. Por eso la inferencia se apoya en intervalos de confianza por clientes y no solo en valores p.
- LB2 es una versión sin covariables del modelo de Paas et al. (2007).
- Los valores SHAP describen asociaciones, no causas.
- **Uso de IA generativa:** el código y la documentación se elaboraron con asistencia de Claude (Anthropic). El autor los revisa y responde por su contenido.

---

## Licencia

- **Código:** [MIT](LICENSE).
- **Datos:** sujetos a las reglas de la competencia de Kaggle. Vea [ATTRIBUTION.md](ATTRIBUTION.md).

La organización de este repositorio toma como referencia el del proyecto [IMFAF](https://github.com/BRAVOUNIX/Framework-Multimodal-Accidentes-Trafico-Dataset-Entrenamiento-Protocolo-MCDM-MODM), de L. Bravo et al.

---

## Cómo citar

```bibtex
@mastersthesis{herencia2026migraciones,
  author = {Herencia Mondrag{\'o}n, Manuel},
  title  = {Predicci{\'o}n temprana de migraciones entre segmentos de clientes financieros
            mediante trayectorias de pertenencia y Reactive {GRASP}},
  school = {Universidad Nacional Mayor de San Marcos},
  year   = {2026},
  note   = {En desarrollo}
}
```

**Contacto:** abra un *issue* en este repositorio.
