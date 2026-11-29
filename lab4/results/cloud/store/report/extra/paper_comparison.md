| Модель | mAP на VOC 2007 test, % |
|---|---|
| R-CNN, AlexNet + регресія боксів (стаття) | 58.5 |
| SPP-net (стаття) | 59.2 |
| DeepID-Net, ZF + def-pooling, одна модель (стаття) | 64.1 |
| AlexNet без def-pooling (наша) | 54.2 |
| AlexNet + def-pooling (наша) | 58.5 |
| GoogLeNet + def-pooling (наша) | 67.5 |
| Ансамбль (наш) | 68.8 |

Умови відрізняються: у статті навчання лише на VOC 2007 і претренування на рівні об'єктів, у нас VOC 2007 train + VOC 2012
trainval і ваги torchvision, навчені на рівні зображень.

| Компонент | Стаття, пункти (ILSVRC 2014 val2) | Наша, пункти (VOC 2007 test) |
|---|---|---|
| Def-pooling | +2.2 | +4.3 |
| Контекст | +0.5 | -0.7 |
| Ансамбль | +2.5 | +1.3 |

Наш def-pooling: AlexNet з def-pooling проти AlexNet без нього. Контекст: AlexNet з def-pooling. Ансамбль: проти найкращої окремої моделі.
