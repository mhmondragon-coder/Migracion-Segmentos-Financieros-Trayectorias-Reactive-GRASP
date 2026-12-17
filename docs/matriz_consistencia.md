# Matriz de consistencia

**Pregunta general.** ¿En qué medida las trayectorias de pertenencia y la selección con Reactive GRASP mejoran el desempeño y la parsimonia de XGBoost para anticipar migraciones entre segmentos, frente a modelos sin trayectorias y otros selectores, bajo validación temporal?

**Proposición general (PG).** El modelo con trayectorias de un GMM congelado y selección con Reactive GRASP equilibra mejor desempeño y parsimonia que los modelos sin trayectorias y que los selectores alternativos.

| Pregunta | Objetivo | Hipótesis o criterio | Regla de decisión | Código |
|---|---|---|---|---|
| **PE1.** ¿Qué tan estable es la segmentación con la que se definen las migraciones, cuando no se usa información futura? | **OE1.** Construir y auditar el panel y una segmentación estable | **PD1** | 0 violaciones temporales y ARI medio ≥ 0,80 | fases 1–3 |
| **PE2.** ¿Cuánto aporta la historia de pertenencia frente a usar solo la información del mes actual? | **OE2.** Diseñar variables de trayectoria y medir su aporte | **HE1** (M2 frente a M1) | Límite inferior del IC 95 % de ΔAP > 0 en h = 1 | fases 3–5 |
| **PE3.** ¿Qué equilibrio entre desempeño, n.º de variables y costo logra Reactive GRASP frente a otros selectores? | **OE3.** Implementar Reactive GRASP | **HE2** (M6 frente a M2) y **HE3** (M6 frente a M5) | HE2: \|S\| ≤ 0,5·p y límite inferior de ΔAP > −0,01. HE3: mediana de ΔF > 0, p < 0,05 con Holm y r ≥ 0,3 | fases 4–5 |
| **PE4.** ¿Cómo cambia la predicción al anticipar uno, dos o tres meses? | **OE4.** Comparar el modelo y las líneas base por horizonte | **CE1** | lift@k ≥ 2 al menos hasta h = 2 | fase 5 |
| **PE5.** ¿Qué tan estables y confiables son las predicciones? | **OE5.** Analizar estabilidad, calibración y explicación | **CE2** | \|ΔAP\| ≤ 0,02, Jaccard ≥ 0,5 y Brier no peor que M2 | fase 6 |

**Decisión sobre la PG**
- **Respaldada:** se cumplen R1 (HE1 en h = 1), R2 (HE2) y R3 (lift@k ≥ 2 en h = 1), y M3–M5 no dominan a M6 en la frontera de Pareto.
- **Respaldo parcial:** se cumplen R1 y R2, pero no R3 o la condición de Pareto.
- **Refutada:** falla R1 o R2.

HE3 se decide por separado. El contraste de M6 frente a LB2 es complementario y no cambia la decisión.
