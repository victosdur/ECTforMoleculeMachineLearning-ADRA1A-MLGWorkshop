import numpy as np
import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns


plt.rcParams.update({
    'font.size': 14,              # tamaño base de fuente
    'axes.titlesize': 16,         # tamaño del título del gráfico
    'axes.labelsize': 16,         # etiquetas de los ejes
    'xtick.labelsize': 12,        # tamaño de los ticks en el eje x
    'ytick.labelsize': 16,        # tamaño de los ticks en el eje y
    'legend.fontsize': 13,        # tamaño de la leyenda
    'figure.titlesize': 16,       # título general (si usas suptitle)
})

fingerprint_list = [
    "ECFP4",
    "MAP4",
    "RDKit",
    "AVALON",
    "MACCS",
    "KR",
    "PubChem",
    "CATS2D",
    "Pharm2D",
    "EState"
]

descriptor_list = [
    "TOPO",
    "RingDesc",
    "FGCount",
    "2DAP",
    "ConstIdx",
    "WalkPath",
    "MolProp",
]

gnns_list = [
    "GCN",
    "GAT",
    "AttentiveFP"
]

method_category={}
for i,elements in enumerate([fingerprint_list,descriptor_list,gnns_list]):
    for element in elements:
        if i == 0:
            method_category[element]="Fingerprint"
        elif i == 1:
            method_category[element]="Descriptor"
        if i == 2:
            method_category[element]="GNN"
method_category["ECT"]="ECT"
method_category["ECT+Fingerprint"]="ECT"
method_category

category_colors = {
    "Fingerprint": "green",
    "Descriptor": "blue",
    "GNN": "orange",
    "ECT": "red"
}

def get_median_order(df, metric):
    df_metric = df[df["metric"] == metric]
    if metric == "R2":
        median_order = df_metric.groupby("Method")["value"].mean().sort_values(ascending=False).index
    else:
        median_order = df_metric.groupby("Method")["value"].mean().sort_values().index
    return median_order

def read_results_file(dataset_path):
    dfs = []

    if not os.path.exists(dataset_path) or len(os.listdir(dataset_path)) == 0:
        return False
    else:
        for filename in os.listdir(dataset_path):
            if filename.endswith('.csv'):
                file_path = os.path.join(dataset_path, filename)
                df = pd.read_csv(file_path)
                
                method_name = os.path.splitext(filename)[0]
                df['Method'] = method_name
                if method_name in fingerprint_list:
                    df['Category'] = "Fingerprint"
                elif method_name in descriptor_list:
                    df['Category'] = "Descriptor"
                elif method_name in gnns_list:
                    df["Category"] = "GNN embedding"
                elif method_name in ["ECT","ECT+Fingerprint"]:
                    df["Category"] = "ECT"

                dfs.append(df)
    return dfs

def concat_results_in_single_csv(results_dfs):
    df_results = pd.concat(results_dfs, ignore_index=True)
    return df_results

def plot_results(results_df, type_split, name):
    fig, axes = plt.subplots(1, 2, figsize=(15, 10))
    results_df_selected = results_df[results_df['dataset']==type_split].copy()

    # Obtener colores por método
    method_colors = {method: category_colors[method_category[method]] for method in results_df_selected["Method"].unique()}

    rmse_order = get_median_order(results_df_selected, "RMSE")
    sns.boxplot(data=results_df_selected[results_df_selected["metric"]=="RMSE"], x="value",y="Method", hue="Category", order=rmse_order, ax=axes[0],legend=False)
    axes[0].set_xlabel('RMSE')
    axes[0].set_ylabel('') 
    # axes[0].set_title(f'RMSE {type_split} error per method for {name} dataset')

    r2_order = get_median_order(results_df_selected, "R2")
    sns.boxplot(data=results_df_selected[results_df_selected["metric"]=="R2"], x="value",y="Method", order=r2_order, hue="Category", ax=axes[1],legend=True)
    axes[1].set_xlabel('R2')
    axes[1].set_ylabel('') 
    axes[1].invert_xaxis()
    # axes[1].set_title(f'R2 {type_split} error per method for {name} dataset')


    plt.legend(title='Representation type')


    plt.legend(title='Representation type')

    plt.tight_layout()
    plt.savefig(f'figures/{name}/boxplotsComparison_{type_split}_{name}.png', dpi=300, bbox_inches='tight')
    plt.close()

def process_comparison(dataset_name, resultsPath="results"):
    datasetResultsPath = os.path.join(resultsPath, dataset_name)

    try:
        os.stat(f"figures/{dataset_name}/")
    except:
        os.mkdir(f"figures/{dataset_name}/")

    results_df = read_results_file(datasetResultsPath)
    if results_df == False: 
        print(f"[X] No results found for {dataset_name} dataset. Please, check the path and try again.\n")
    else:
        results_df = concat_results_in_single_csv(results_df)
        plot_results(results_df, "train", dataset_name)
        plot_results(results_df, "test", dataset_name)

        print(f"Done for {dataset_name} dataset. Plots saved at figures/{dataset_name}/")

def main():
    resultsPath = "results"
    datasetName = "ADRA1A"
    process_comparison(datasetName, resultsPath)

if __name__ == "__main__":
    main()