import Proyecto as py

anl = py.Analisis('comentarios 4.csv')
visualizacion = py.Visualizacion('Analisis actualizado.csv')
#print(anl.cargadt())

#print(anl.analisissent())
#print(visualizacion.prueba())
#print(visualizacion.nube_palabras())

#
print(visualizacion.graficos_sentimientos())