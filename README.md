# Классификация таблеток

![Demo](demo.gif)

Учебный проект по классификации лекарственных таблеток по изображению. Основная логика обучения и эксперименты находятся в файле `solution.ipynb`. Для локальной демонстрации интерфейса используется `gradio_app.py`.

## TensorBoard метрики

На графиках ниже показаны кривые обучения:  
- слева — точность на валидации (val_acc),  
- справа — функция потерь на валидации (val_loss).

![TensorBoard](tensorboard.png)

## Отчёт классификации

Ниже приведён отчёт (`classification_report`) на валидационном наборе:

```
                                  precision    recall  f1-score   support

                 acc_long_600_mg       1.00      1.00      1.00         6
               advil_ultra_forte       1.00      1.00      1.00         6
                   akineton_2_mg       1.00      1.00      1.00         6
      algoflex_forte_dolo_400_mg       1.00      1.00      1.00         6
           algoflex_rapid_400_mg       1.00      1.00      1.00         6
                algopyrin_500_mg       1.00      1.00      1.00         6
             ambroxol_egis_30_mg       1.00      1.00      1.00         6
                  apranax_550_mg       1.00      1.00      1.00         6
            aspirin_ultra_500_mg       0.86      1.00      0.92         6
                    atoris_20_mg       1.00      1.00      1.00         6
         atorvastatin_teva_20_mg       0.86      1.00      0.92         6
                   betaloc_50_mg       0.86      1.00      0.92         6
                        bila_git       1.00      1.00      1.00         6
           c_vitamin_teva_500_mg       1.00      1.00      1.00         6
                       calci_kid       1.00      1.00      1.00         6
                  cataflam_50_mg       0.86      1.00      0.92         6
             cataflam_dolo_25_mg       1.00      1.00      1.00         6
                 cetirizin_10_mg       1.00      0.83      0.91         6
                         cold_fx       1.00      1.00      1.00         6
                         coldrex       1.00      1.00      1.00         6
                    concor_10_mg       1.00      1.00      1.00         6
                     concor_5_mg       1.00      1.00      1.00         6
               condrosulf_800_mg       1.00      1.00      1.00         6
                 controloc_20_mg       1.00      1.00      1.00         6
covercard_plus_10_mg_2_5_mg_5_mg       1.00      1.00      1.00         6
                    coverex_4_mg       1.00      1.00      1.00         6
           diclopram_75-mg_20-mg       1.00      1.00      1.00         6
              dorithricin_mentol       1.00      1.00      1.00         6
                  dulsevia_60_mg       1.00      1.00      1.00         6
                  enterol_250_mg       1.00      0.83      0.91         6
      favipiravir_meditop_200_mg       0.86      1.00      0.92         6
                   ibumax_400_mg       1.00      1.00      1.00         6
               jutavit_c_vitamin       1.00      1.00      1.00         6
                    jutavit_cink       0.80      0.67      0.73         6
          kalcium_magnezium_cink       1.00      1.00      1.00         6
                        kalium_r       1.00      1.00      1.00         6
            koleszterin_kontroll       1.00      1.00      1.00         6
                        lactamed       1.00      1.00      1.00         6
                     lactiv_plus       0.71      0.83      0.77         6
                   laresin_10_mg       1.00      1.00      1.00         6
            letrox_50_mikrogramm       1.00      1.00      1.00         6
                  lordestin_5_mg       1.00      1.00      1.00         6
          merckformin_xr_1000_mg       1.00      1.00      1.00         6
                        meridian       1.00      1.00      1.00         6
                metothyrin_10_mg       0.75      1.00      0.86         6
       mezym_forte_10_000_egyseg       1.00      1.00      1.00         6
                        milgamma       1.00      1.00      1.00         6
                  milurit_300_mg       1.00      1.00      1.00         6
                 naprosyn_250_mg       1.00      1.00      1.00         6
          narva_sr_1_5_mg_retard       0.86      1.00      0.92         6
       naturland_d_vitamin_forte       1.00      0.50      0.67         6
           nebivolol_sandoz_5_mg       0.67      1.00      0.80         6
                      neo_citran       1.00      1.00      1.00         6
neo_ferro_folgamma_114_mg_0_8_mg       1.00      1.00      1.00         6
                   nolpaza_20_mg       1.00      1.00      1.00         6
                normodipine_5_mg       0.83      0.83      0.83         6
                     novo_c_plus       1.00      1.00      1.00         6
            nurofen_forte_400_mg       1.00      1.00      1.00         6
                         ocutein       1.00      1.00      1.00         6
                   olicard_60_mg       0.80      0.67      0.73         6
                  quamatel_40_mg       1.00      0.83      0.91         6
                 rubophen_500_mg       0.86      1.00      0.92         6
           salazopyrin_en_500_mg       1.00      1.00      1.00         6
                      sedatif_pc       1.00      0.50      0.67         6
               semicillin_500_mg       1.00      1.00      1.00         6
                     sicor_10_mg       1.00      0.83      0.91         6
                  sinupret_forte       1.00      1.00      1.00         6
                strepfen_8_75_mg       1.00      1.00      1.00         6
                       strepsils       1.00      1.00      1.00         6
            teva_ambrobene_30_mg       0.83      0.83      0.83         6
            teva_enterobene_2_mg       0.83      0.83      0.83         6
               theospirex_150_mg       0.80      0.67      0.73         6
             tricovel_tricoage45       1.00      1.00      1.00         6
                    tritace_5_mg       1.00      1.00      1.00         6
          tritace_hct_5_mg_25_mg       1.00      0.67      0.80         6
                         urotrin       0.86      1.00      0.92         6
                         urzinol       0.86      1.00      0.92         6
                  valeriana_teva       1.00      1.00      1.00         6
                verospiron_25_mg       0.86      1.00      0.92         6
                          vita_c       1.00      0.83      0.91         6
    vitamin_d3_fresenius_1000_ne       1.00      1.00      1.00         6
       voltaren_dolo_rapid_25_mg       1.00      1.00      1.00         6
                     xeter_20_mg       1.00      1.00      1.00         6
                     zadex_60_mg       1.00      1.00      1.00         6

                        accuracy                           0.95       504
                       macro avg       0.96      0.95      0.95       504
                    weighted avg       0.96      0.95      0.95       504
```

Основной код: `solution.ipynb`
