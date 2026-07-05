import pandas as pd
import os
import sys
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# 處理路徑：確保能抓到 userPackage 與 MLProcess
current_dir = os.path.dirname(os.path.abspath(__file__))
parent = os.path.join(current_dir, "..")
sys.path.append(parent)

from userPackage.Package_Encode import EncodeAllFeatures
from userPackage.LoadDataset import LoadDataset
from MLProcess.Predict import Predict

# ================= 1. 核心邏輯類別 =================
class PredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Neuro AI Agent")
        self.root.geometry("700x500")

        # 設定固定參數
        self.data_name = 'HemoPi_1'
        self.normalize_method = 'standard'
        self.scaler_path = f"../data/param/{self.data_name}_{self.normalize_method}Scaler.pkl"
        self.json_path = f"../data/param/{self.data_name}_featureTypeDict.json"
        self.train_f290_path = "../data/mlData/290/train_F290.csv"
        self.model_dir = "../data/finalModel/"
        self.output_dir = "../data/mlScore/"
        self.model_names = ['lightgbm_final']

        self.selected_file = tk.StringVar()
        self.setup_ui()

    def setup_ui(self):
        # 標題
        tk.Label(self.root, text="Neuro Peptide Predictor", font=("Arial", 16, "bold")).pack(pady=10)

        # 檔案選取區域
        file_frame = tk.Frame(self.root)
        file_frame.pack(pady=10, padx=20, fill='x')
        
        tk.Entry(file_frame, textvariable=self.selected_file, state='readonly').pack(side='left', expand=True, fill='x', padx=5)
        tk.Button(file_frame, text="瀏覽 FASTA", command=self.browse_file).pack(side='right')

        # 執行按鈕
        self.run_btn = tk.Button(self.root, text="開始預測", command=self.run_prediction, bg="#4CAF50", fg="white", font=("Arial", 12, "bold"), height=2)
        self.run_btn.pack(pady=20)

        # 狀態顯示
        self.status_label = tk.Label(self.root, text="等待操作...", fg="blue")
        self.status_label.pack()

        # 結果預覽表格
        self.tree = ttk.Treeview(self.root, columns=("ID", "Score", "Label"), show='headings', height=8)
        self.tree.heading("ID", text="序列 ID")
        self.tree.heading("Score", text="平均分數")
        self.tree.heading("Label", text="預測結果")
        self.tree.pack(pady=10, padx=20, fill='both', expand=True)

    def browse_file(self):
        filename = filedialog.askopenfilename(title="選擇 FASTA 檔案", filetypes=[("FASTA files", "*.fasta *.fa"), ("All files", "*.*")])
        if filename:
            self.selected_file.set(filename)

    def get_feature_list(self, csv_path):
        df = pd.read_csv(csv_path, index_col=[0], nrows=0)
        return [col for col in df.columns if col != 'y']

    def fasta_to_model_input(self, fasta_dict, feat_list):
        encodeObj = EncodeAllFeatures()
        encodeObj.dataEncodeSetup(b_loadJson=True, loadJsonPath=self.json_path)
        input_data_dict = {0: fasta_dict, 1: None, -1: None}
        
        raw_encode_df = encodeObj.dataEncodeOutPut(dataDict=input_data_dict)
        nmlz_df = encodeObj.dataNormalization(
            encodeTrainDf=None,
            encodeIndpDf=raw_encode_df,
            normalization='standard',
            loadNmlzScalerPklPath=self.scaler_path,
            b_loadPkl=True
        )
        return nmlz_df[feat_list]

    def run_prediction(self):
        input_path = self.selected_file.get()
        if not input_path:
            messagebox.showwarning("提示", "請先選擇一個 FASTA 檔案！")
            return

        try:
            self.status_label.config(text="正在讀取序列...", fg="orange")
            self.root.update()

            # A. 讀取與清洗
            ldObj = LoadDataset(minSeqLength=5)
            raw_fasta_dict = ldObj.readFasta(input_path)
            if not raw_fasta_dict:
                raise ValueError("無法解析 FASTA 內容。")

            my_seq_dict = {k: v.replace('-', '').upper() for k, v in raw_fasta_dict.items() if len(v) >= 5}

            # B. 特徵轉換
            self.status_label.config(text="正在進行特徵編碼與標準化...")
            self.root.update()
            features_290 = self.get_feature_list(self.train_f290_path)
            X_test = self.fasta_to_model_input(my_seq_dict, features_290)

            # C. 載入模型預測
            self.status_label.config(text="模型預測中...")
            self.root.update()
            
            loaded_models = []
            for m_name in self.model_names:
                m_path = os.path.join(self.model_dir, f"{m_name}.pkl")
                with open(m_path, 'rb') as f:
                    loaded_models.append(joblib.load(f))

            X_test_with_y = X_test.copy()
            X_test_with_y['y'] = 0
            pred_obj = Predict(dataX=X_test_with_y, modelList=loaded_models)
            _, prob_vectors = pred_obj.doPredict()

            # D. 整理結果
            results = pd.DataFrame(prob_vectors, index=self.model_names, columns=X_test.index).T
            results['Average_Score'] = results.mean(axis=1)
            results['Final_Label'] = results['Average_Score'].apply(
                lambda x: "neuropeptide" if x >= 0.5 else "non_neuropeptide"
            )

            # E. 儲存與顯示
            os.makedirs(self.output_dir, exist_ok=True)
            save_path = os.path.join(self.output_dir, "gui_prediction_results.csv")
            results.to_csv(save_path)

            self.update_treeview(results)
            self.status_label.config(text=f"預測完成！結果已儲存。", fg="green")
            messagebox.showinfo("成功", f"預測任務完成！\n檔案儲存於: {save_path}")

        except Exception as e:
            self.status_label.config(text="發生錯誤", fg="red")
            messagebox.showerror("錯誤", f"執行過程中出錯：\n{str(e)}")

    def update_treeview(self, df):
        # 清除舊數據
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        # 插入新數據 (顯示前 50 筆避免介面卡頓)
        for idx, row in df.head(50).iterrows():
            self.tree.insert("", "end", values=(idx, f"{row['Average_Score']:.4f}", row['Final_Label']))

# ================= 2. 啟動程式 =================
if __name__ == "__main__":
    root = tk.Tk()
    app = PredictorApp(root)
    root.mainloop()