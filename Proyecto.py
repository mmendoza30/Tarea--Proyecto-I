import os
import pandas as pd
from transformers import pipeline
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse

class Analisis:
    def __init__(self, ruta):
        self.ruta = ruta

    def cargadt(self):
        if(os.path.isfile(self.ruta)):
            df = pd.read_csv(self.ruta, delimiter=';', encoding='latin-1')

            if (df.shape[1] != 3):
                raise ValueError("El archivo no es compatible")
            else:
                return df
        else:
            raise ValueError("No es un archivo válido")

    def analisissent(self):
        datos = self.cargadt()
        analisis = pipeline('sentiment-analysis', model='nlptown/bert-base-multilingual-uncased-sentiment')
        datos['Calificacion'] = datos['texto'].apply(lambda x: analisis(x)[0]['label'])
        datos['Calificacion'] = datos['Calificacion'].str.replace('stars','estrellas')
        datos['Calificacion'] = datos['Calificacion'].str.replace('star','estrella')
        datos.to_csv('Analisis actualizado.csv', sep=';', index=False, encoding='latin-1')
        return datos['Calificacion']

class Visualizacion:
    def __init__(self, ruta):
        self.ruta = ruta

    def prueba(self):
        if (os.path.isfile(self.ruta)):
            df = pd.read_csv(self.ruta, delimiter=';', encoding='latin-1')
            return df
        else:
            raise ValueError("No es un archivo válido")

    def nube_palabras(self):
        df = self.prueba()


        stop_words = ["el", "la", "los", "las", "un", "una", "unos", "unas", "del", "de", "en", "por", "para", "con",
                      "sobre", "entre", "sin", "como", "pero", "si", "que", "quien", "y", "o", "ni", "cuando", "porque",
                      "esta", "está", "estaba", "estas", "estaban", "ellos", "ellas", "nosotros", "nosotras", "yo",
                      "tú",
                      "él", "ella", "usted", "mismo", "mismos", "tanta", "tantos", "tanta", "tan", "cual", "cuales",
                      "aunque",
                      "además", "entre", "al", "por", "muy", "ser", "fue", "sería", "hacer", "hizo", "haciendo", "sido",
                      "siendo", "ya", "ahora", "antes", "después", "mientras", "nunca", "siempre", "alrededor",
                      "debido",
                      "acerca", "de", "a", "es", "me", "son", "te", "nos", "las", "lo", "si", "su", "sus", "mi", "mis",
                      "tú", "él", "ella", "nosotros", "ellas", "nosotras", "este", "está", "ha", "han", "hay", "fue",
                      "sería", "todo", "todos", "toda", "todas", "mucho", "mucha", "muchos", "muchas", "tan", "cual",
                      "cuales", "ningún", "ninguna", "ningunos", "ningunas", "algún", "alguna", "algunas", "alguno",
                      "algunos", "uno", "una", "unos", "unas", "su", "sus", "se", "porque", "según", "como", "hasta",
                      "durante", "entre", "además", "siempre", "solo", "solamente", "siquiera", "nada", "ninguna",
                      "ninguno",
                      "cada", "algún", "unos", "muchos", "menos", "más", "mismo", "mismos", "deber", "debe", "debería",
                      "deberían", "ser", "estar", "hacer", "tener", "haber", "quien", "quienes", "cómo", "cuál",
                      "cuáles",
                      "cuanto", "cuanta", "donde", "cuando", "quién", "que", "cual", "cuales", "la", "las", "los",
                      "aqui", "allí",
                      "cuando", "ya", "bien", "más"]


        nube = []
        for i in df["texto"]:
            # Convertir a minúsculas
            i = i.lower()
            # Separar en palabras
            palabras = i.split()
            # Filtrar las palabras que no son stopwords
            for palabra in palabras:
                if palabra not in stop_words:
                    nube.append(palabra.capitalize())
        print(f"Cantidad de palabras totales: {len(nube)}")

        # Unir palabras
        texto_nube = " ".join(nube)

        # Crear nube
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(texto_nube)

        # Mostrar nube
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.show()

    def graficos_sentimientos(self):
        df = self.prueba()

        # Graficos de sentimientos

        # Categorizar los valores del sentimient
        sentimiento_transformacion = {1: "Positivo", 0: "Negativo"}

        # Reemplazar valores por categorías
        df['sentimiento'] = df['sentimiento'].map(sentimiento_transformacion)

        # Contar las veces que aparece cada sentimiento
        sentimiento_counts = df['sentimiento'].value_counts()

        # Gráficos

        #Barras
        plt.figure(figsize=(8, 6))
        sentimiento_counts.plot(kind='bar', color=['#008000', '#FF0000'])
        plt.title('Frecuencia de Sentimientos', fontsize=16)
        plt.xlabel('Sentimiento', fontsize=12)
        plt.ylabel('Frecuencia', fontsize=12)
        plt.xticks(rotation=0)
        plt.show()

        # Circular
        plt.figure(figsize=(8, 6))
        sentimiento_counts.plot(kind='pie', autopct='%1.1f%%', colors=['#008000', '#FF0000'], startangle=90,
                                legend=False)
        plt.title('Proporción de Sentimientos', fontsize=16)
        plt.ylabel('')
        plt.show()

api = FastAPI(title="Api de Analisis de Sentimiento", description="Api para realizar analisis de los sentimientos")
@api.get("/sentimientos")
def sentimientos():
    try:
        anl = Analisis('comentarios 4.csv')
        print(anl.cargadt())
        anl.analisissent
        return JSONResponse(content=anl.analisissent)
    except Exception as e:
        return JSONResponse(
            content={"error": f"Error al analizar los sentimientos: {str(e)}"},
            status_code=500
        )
        
        
@api.get("/wcloud")
def wcloud():
    try:
        visualizacion = Visualizacion('Analisis actualizado.csv')
        print(visualizacion.nube_palabras())
    except Exception as e:
        return JSONResponse(
            content={"error": f"Error con world cloud: {str(e)}"},
            status_code=500
        )