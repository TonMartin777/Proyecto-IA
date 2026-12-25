# Simulador de sigilo con Q-learning

Un infiltrado aprende con Q-learning a llegar a un objetivo sin que lo vean los guardias.

## Uso

```
python main.py
```

El programa pregunta el mapa, los guardias, el infiltrado, el radio de visión y el ruido. Para entrenar en el mapa mediano, usa ruido 0, 10000 episodios y 160 pasos.

## Experimentos

Per un mapa medio no es suficiente con los valores por defecto. Aplicamos un limite de 10000 episodios i 160 pasos.

```
python experimentos.py --max-steps 160 --episodios 10000
python graficas.py
```

El primer comando tarda unas 3 horas y sobrescribe `resultados/`. El segundo crea las figuras en `figuras/`.
