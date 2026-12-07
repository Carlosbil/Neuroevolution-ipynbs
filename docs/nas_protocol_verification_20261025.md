# Verificación del protocolo NAS y comparación con Rey-Paredes

Fecha: 25 de octubre de 2026. Código revisado: commit `c210fa467181d5424e6e0cc31e091a0ebfaed883`, más el estado local disponible. Aquí «generador» significa el algoritmo de búsqueda evolutiva de arquitecturas (NAS).

## Conclusión

La implementación actual separa los sujetos del test global de toda la búsqueda NAS. Los pesos de un candidato se optimizan únicamente con el entrenamiento de su fold; la validación interna selecciona épocas y proporciona el fitness que guía la búsqueda. Por tanto, no sería exacto afirmar que el NAS solo utiliza el entrenamiento de cada fold y nunca su validación. Tampoco se realizan cinco búsquedas NAS independientes con cinco tests externos: hay una búsqueda común sobre los cinco folds internos de las 70 personas de entrenamiento global.

El test global es el conjunto reservado para evaluar la arquitectura elegida. La repetición de cinco entrenamientos finales usa las mismas 20 personas de test, no cinco grupos independientes.

## Pruebas sobre los datos actuales

Se ha ejecutado una auditoría nueva sobre `manifest.csv`, `people.csv`, las tres particiones globales y los diez CSV de folds del dataset activo `artifacts/old_vowels_dataset`.

| Partición global | Personas | Audios reales | Audios generados |
|---|---:|---:|---:|
| Entrenamiento | 70 | 210 | 8.399 |
| Validación | 10 | 30 | 1.200 |
| Test | 20 | 60 | 0 |

| Fold interno | Personas train | Personas val | Personas compartidas train/val | Personas de test dentro del fold |
|---|---:|---:|---:|---:|
| 1 | 56 | 14 | 0 | 0 |
| 2 | 56 | 14 | 0 | 0 |
| 3 | 56 | 14 | 0 | 0 |
| 4 | 56 | 14 | 0 | 0 |
| 5 | 56 | 14 | 0 | 0 |

La auditoría comprueba además que:

- Las diez personas de validación global tampoco aparecen en los folds internos.
- Cada una de las 70 personas aparece exactamente una vez en validación interna.
- Los identificadores de grabación fuente no se comparten entre train y val de un mismo fold.
- Las variantes conservadas mantienen la persona de su grabación fuente.
- La unión de grabaciones train/val de cada fold coincide con el entrenamiento global, sin grabaciones compartidas entre ambos subconjuntos.
- El test contiene únicamente datos reales.

Pruebas reproducibles:

- [Auditoría ejecutable](../artifacts/protocol_audit_20261025/verify_subject_separation.py).
- [Resultado y hashes SHA-256 de los CSV](../artifacts/protocol_audit_20261025/subject_separation.json).
- [Contexto de verificación y hashes del código](../artifacts/protocol_audit_20261025/verification_context.json).

Ejecución desde la raíz del repositorio:

```powershell
python artifacts/protocol_audit_20261025/verify_subject_separation.py
```

Este script audita las identidades y relaciones de los CSV. No vuelve a comprobar los valores de todas las matrices de características ni reconstruye las ejecuciones históricas.

## Pruebas en el código

1. **Entrenamiento de pesos:** `neuroevolution/evolution/fitness.py`, función `train_fold_in_thread`, solicita `eval_split='validation'`. El bucle con `backward()` y `optimizer.step()` recorre únicamente `fold_train_loader` (líneas 488–503 en la revisión). Las métricas de `fold_validation_loader` se calculan después, para selección de estado y parada temprana (líneas 523–547).
2. **Archivos cargados:** en el mismo módulo, `_load_fold_data_uncached` carga train y val para `eval_split='validation'`. La carga de test pertenece a las ramas explícitas de test o de todos los splits; no se solicita en el entrenamiento evolutivo.
3. **Fitness NAS:** `aggregate_fold_results` promedia los resultados de validación de los cinco folds y registra `fitness_split='validation'` (líneas 275–317). `neuroevolution/evolution/engine.py` selecciona `best_individual` por ese fitness (líneas 1051–1053). La validación interna influye, por diseño, en las arquitecturas que sobreviven.
4. **Separación de sujetos:** `scripts/prepare_old_vowels_dataset.py`, funciones `assign_reference_splits`, `partition_rows` y `validate_groups`, exige 35/5/10 personas por clase en train/val/test y genera folds exclusivamente a partir del train global. `exclude_generated_test` descarta los generados de las personas de test.
5. **Validación global:** `test.ipynb`, bloque de `MonitoredVowelsEvolution`, calcula F1 y accuracy de monitorización después de la evaluación de la generación y los añade a `generation_stats`; no sustituye el fitness del candidato por esas métricas.
6. **Test final:** el bloque 8 de `test.ipynb` recupera la arquitectura ganadora antes de crear los loaders finales, comprueba la disjunción de los 20 sujetos de test respecto a train/val, realiza cinco entrenamientos con semillas distintas y guarda todos los resultados. `neuroevolution/evaluation/cross_validation.py`, función `evaluate_single_fold`, restaura el estado elegido por validación antes de evaluar test (líneas 423–464).

## Pruebas automatizadas ejecutadas

Se han ejecutado estos tres archivos, con **23 pruebas superadas, cero fallos y cero errores**:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_validation_test_split_protocol.py tests/test_train_validation_test_protocol.py tests/test_fold_checkpoint_selection_metric.py -q --basetemp <directorio_nuevo> --junitxml=artifacts/protocol_audit_20261025/protocol_tests.xml
```

El directorio temporal debe ser nuevo porque pytest gestiona su contenido. La ejecución verificada utilizó un directorio único dentro de `artifacts/protocol_audit_20261025`.

Una prueba especialmente relevante es `test_evolution_fitness_uses_validation_not_test`: asigna etiquetas opuestas a validación y test para que mezclarlos cambie el F1; comprueba que el fitness obtenido sigue siendo el de validación. Otra prueba utiliza una validación con accuracy del 100% y un test con accuracy del 0%, y comprueba que se reporta el resultado de test después de seleccionar con validación, sin confundir ambas métricas.

[Registro JUnit de la ejecución](../artifacts/protocol_audit_20261025/protocol_tests.xml). Las tres advertencias de scikit-learn corresponden a ejemplos artificiales de una sola clase utilizados en las pruebas. Esta ejecución de verificación fue en CPU con PyTorch 2.14.0+cpu; no es un experimento de búsqueda ni demuestra los resultados de una ejecución de producción.

## Comparación con Marta Rey-Paredes

Fuente: [artículo descargado](references/Rey-Paredes_2025_Raw_Voice_Waveforms_Parkinson_GAN.pdf), apartado III.C.6, página impresa 78 (página 7 del PDF), y tabla 3, página impresa 81.

El artículo describe cinco folds estratificados por hablante, con 60 personas de entrenamiento, 20 de validación y 20 de test por fold. En los experimentos con aumento usa datos sintéticos en entrenamiento y validación, y reales en test. Sus resultados se resumen entre folds.

Nuestro protocolo actual usa una búsqueda NAS con cinco folds internos dentro de 70 personas y un test global fijo de 20. Las cinco evaluaciones finales cambian la semilla, no los sujetos. La búsqueda añade además selección de arquitectura, mientras que el artículo estudia familias de clasificadores concretas y sus configuraciones experimentales.

La coincidencia en PC-GITA y en el uso de test real no hace idénticas las evaluaciones. Los números publicados pueden utilizarse como referencia bibliográfica indirecta; no acreditan una comparación controlada de superioridad. Para esa comparación deben reentrenarse las arquitecturas de referencia de Marta bajo las mismas particiones, entrada, datos disponibles y regla de selección que el modelo NAS. Si se adopta en cambio validación externa de cinco folds para evaluar todo el procedimiento NAS, la búsqueda debe repetirse sin acceso al test externo de cada fold.

## Alcance y comprobación pendiente para una arquitectura concreta

La evidencia anterior verifica el código y las asignaciones actuales. No certifica que una arquitectura histórica se haya seleccionado usando exclusivamente estas particiones. No se ha encontrado `evolution_progress.json` en las carpetas actuales por defecto `artifacts/test_old_vowels_audio` o `artifacts/test_old_vowels_spectrogram`. Para acreditar el experimento concreto debe vincularse el ID de la arquitectura ganadora con su progreso/configuración guardados y con los hashes o IDs de las particiones utilizadas. Reiniciar los pesos de una arquitectura elegida anteriormente con acceso a los sujetos de test no elimina ese acceso previo durante la selección.

## Respuesta propuesta al profesor

He revisado el protocolo de búsqueda NAS y la separación por sujetos en la implementación actual. Los pesos de cada candidato se ajustan únicamente con el train de su fold (56 personas); las otras 14 personas de ese fold se utilizan para validación y para calcular el fitness que guía la búsqueda. Estos cinco folds contienen exclusivamente las 70 personas de entrenamiento global. He comprobado en los CSV que no comparten personas ni grabaciones fuente entre train y val dentro de cada fold y que ninguno contiene personas del test global. Las 20 personas de test, con 60 grabaciones reales y sin variantes sintéticas, quedan fuera de toda la búsqueda. La arquitectura se fija antes de evaluar ese test y los cinco entrenamientos finales repiten las mismas particiones con distintas semillas.

Conviene precisar que el NAS sí utiliza la validación interna para seleccionar arquitecturas: no se ejecutan cinco búsquedas independientes con cinco tests externos. La separación está verificada en el código y los datos actuales, con una auditoría reproducible y 23 pruebas automatizadas superadas; para acreditar una arquitectura concreta debo adjuntar además su registro de búsqueda y las particiones efectivamente utilizadas.

Respecto a Marta, su artículo emplea cinco folds externos con reparto 60/20/20, mientras que mi protocolo reserva un test global fijo y usa folds internos para la búsqueda. Por tanto, los resultados publicados se consideran una referencia indirecta. Una comparación experimental controlada requiere reentrenar sus modelos con mis mismas particiones y condiciones de evaluación; no afirmaría superioridad basándome únicamente en la comparación de las medias publicadas.
