import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import os
import pandas as pd

from data_loader import load_data, get_label_distribution, get_feature_columns
from fatigue_detector import train_model, predict_single
from visualizer import plot_label_distribution, plot_feature_importance, plot_prediction_result

class EEGApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EEG Mental Fatigue Detector")
        self.geometry("960x700")
        self.configure(bg="#1E1E2E")
        self.model = None
        self.X_test = None
        self.y_test = None
        self.df = None
        self.build_ui()

    def build_ui(self):
        tk.Label(self, text="EEG Mental Fatigue Detection System",
                 font=("Helvetica Neue", 18, "bold"),
                 fg="#CDD6F4", bg="#1E1E2E").pack(pady=(18, 2))
        tk.Label(self, text="Real EEG Brainwave Dataset  |  Amity University Punjab",
                 font=("Helvetica Neue", 10),
                 fg="#A6ADC8", bg="#1E1E2E").pack(pady=(0, 10))

        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=20)

        btn_frame = tk.Frame(self, bg="#1E1E2E")
        btn_frame.pack(pady=14)

        self.train_btn = tk.Button(btn_frame,
            text="  Train Model on EEG Data",
            font=("Helvetica Neue", 12, "bold"),
            bg="#89B4FA", fg="#1E1E2E", relief="flat",
            padx=16, pady=8, cursor="hand2",
            command=self._train_thread)
        self.train_btn.grid(row=0, column=0, padx=10)

        self.predict_btn = tk.Button(btn_frame,
            text="  Predict Random Sample",
            font=("Helvetica Neue", 12, "bold"),
            bg="#A6E3A1", fg="#1E1E2E", relief="flat",
            padx=16, pady=8, cursor="hand2",
            state="disabled",
            command=self._predict_thread)
        self.predict_btn.grid(row=0, column=1, padx=10)

        self.dist_btn = tk.Button(btn_frame,
            text="  Show Dataset Chart",
            font=("Helvetica Neue", 12, "bold"),
            bg="#CBA6F7", fg="#1E1E2E", relief="flat",
            padx=16, pady=8, cursor="hand2",
            state="disabled",
            command=self._dist_thread)
        self.dist_btn.grid(row=0, column=2, padx=10)

        self.status_var = tk.StringVar(value="Click 'Train Model' to begin")
        tk.Label(self, textvariable=self.status_var,
                 font=("Helvetica Neue", 11),
                 fg="#A6E3A1", bg="#1E1E2E").pack(pady=6)

        self.acc_var = tk.StringVar(value="")
        tk.Label(self, textvariable=self.acc_var,
                 font=("Helvetica Neue", 13, "bold"),
                 fg="#FAB387", bg="#1E1E2E").pack(pady=2)

        self.chart_label = tk.Label(self, bg="#1E1E2E")
        self.chart_label.pack(fill="both", expand=True, padx=24, pady=10)

        tk.Label(self, text="Status: Ready",
                 font=("Helvetica Neue", 9),
                 fg="#6C7086", bg="#181825").pack(fill="x", side="bottom")

    def _train_thread(self):
        self.train_btn.config(state="disabled", text="  Training...")
        self.status_var.set("Loading dataset and training Random Forest...")
        threading.Thread(target=self._train, daemon=True).start()

    def _train(self):
        try:
            self.df = load_data()
            self.model, self.X_test, self.y_test, acc = train_model()
            self.after(0, self._after_train, acc)
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", str(e)))
            self.after(0, lambda: self.train_btn.config(state="normal", text="  Train Model on EEG Data"))

    def _after_train(self, acc):
        self.acc_var.set(f"Model Accuracy: {acc*100:.2f}%")
        self.status_var.set("Model trained! Now predict a sample or view dataset chart.")
        self.train_btn.config(state="normal", text="  Train Model on EEG Data")
        self.predict_btn.config(state="normal")
        self.dist_btn.config(state="normal")

        path = plot_feature_importance(
            self.model,
            get_feature_columns(self.df)
        )
        self._show_chart(path)

    def _predict_thread(self):
        self.predict_btn.config(state="disabled", text="  Predicting...")
        threading.Thread(target=self._predict, daemon=True).start()

    def _predict(self):
        try:
            sample = self.X_test.sample(1).values[0]
            result = predict_single(self.model, sample)
            path = plot_prediction_result(result)
            self.after(0, self._after_predict, result, path)
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", str(e)))
        finally:
            self.after(0, lambda: self.predict_btn.config(state="normal", text="  Predict Random Sample"))

    def _after_predict(self, result, path):
        self.status_var.set(f"Prediction: {result['fatigue_state']}  |  Confidence: {result['confidence']}%")
        self._show_chart(path)

    def _dist_thread(self):
        self.dist_btn.config(state="disabled", text="  Loading...")
        threading.Thread(target=self._dist, daemon=True).start()

    def _dist(self):
        try:
            counts = get_label_distribution(self.df)
            path = plot_label_distribution(counts)
            self.after(0, lambda: self._show_chart(path))
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", str(e)))
        finally:
            self.after(0, lambda: self.dist_btn.config(state="normal", text="  Show Dataset Chart"))

    def _show_chart(self, path):
        if not os.path.exists(path):
            return
        win_w = max(self.winfo_width() - 48, 800)
        img = Image.open(path)
        ratio = win_w / img.width
        new_h = int(img.height * ratio)
        img = img.resize((win_w, new_h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self.chart_label.config(image=photo)
        self.chart_label._photo = photo

if __name__ == "__main__":
    app = EEGApp()
    app.mainloop()
