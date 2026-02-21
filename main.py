from tkinter import *
import tkinter as tk
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageDraw
from scipy.ndimage import center_of_mass, shift

model = load_model("Digit recogniser.h5")
print("model loaded")

class DigitRecogniserApp:
    def __init__(self,model):
        self.model = model
        self.window = tk.Tk()
        self.window.title("Digit Recogniser App")
        self.canvas = tk.Canvas(self.window, width=500,height=500, bg="white")
        self.canvas.grid(row=0,column=0,pady=2,padx=2)
        self.canvas.bind("<B1-Motion>",self.draw)
        self.label = tk.Label(self.window,text="Draw a digit",font=("Arial",24))
        self.label.grid(row=0,column=1,padx=2,pady=2)
        self.clears = tk.Button(self.window,text="clear",font=("arial",14),command=self.clear)
        self.clears.grid(row=1,column=0,padx=2,pady=2)
        self.predicts = tk.Button(self.window,text="Predict",font=("arial",14),command=self.predict)
        self.predicts.grid(row=1,column=1,padx=2,pady=2)
        self.image = Image.new("L",(500,500),color="white")
        self.draw_obj = ImageDraw.Draw(self.image)

    def draw(self,event):
        x,y = event.x,event.y
        r = 8
        self.canvas.create_oval(x-r,y-r,x+r,y+r,fill="black",outline="black")
        self.draw_obj.ellipse([x-r,y-r,x+r,y+r], fill=0)

    def preprocess(self):
        image = self.image.resize((28,28)).convert("L")
        image = np.array(image)
        image = 255-image
        image = image/255.0
        cy,cx = center_of_mass(image)
        shift_x = int(np.round(14-cx))
        shift_y = int(np.round(14-cy))
        image = shift(image,shift=(shift_y,shift_x), mode = "constant", cval=0.0)
        image = np.expand_dims(image, axis=0)
        return image
    
    def predict(self):
        image = self.preprocess()
        prediction = self.model.predict(image)
        digit = np.argmax(prediction)
        self.label.config(text="Prediction:{}".format(digit))

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L",(500,500),color="white")
        self.draw_obj = ImageDraw.Draw(self.image)
        self.label.config(text="Draw a digit",font=("Arial",24))

 
    def run(self):
        self.window.mainloop()
app = DigitRecogniserApp(model)
app.run()

