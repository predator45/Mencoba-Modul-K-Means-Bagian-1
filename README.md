# Mencoba-Modul-K-Means-Bagian-1
tugas Pertemuan 12 bagian 1

baca = pd.read_csv("go_track_tracks.csv")
baca.head()
<img width="1940" height="1020" alt="{52C04EB0-5DE8-4C6E-BD87-EA1AA8E57754}" src="https://github.com/user-attachments/assets/09dc1037-e5b6-497c-80b1-67816d068a91" />

baca.info()
<img width="1955" height="704" alt="{D11FD92C-7EE1-496D-92DA-5C62C87B9AAA}" src="https://github.com/user-attachments/assets/8e6f051f-4f5f-40f0-8758-db0757624cb4" />

baca = baca.drop(["linha"], axis=1)
baca.head()
<img width="1931" height="633" alt="{77EA1DC5-5791-4105-8B9B-1A7A96C2799B}" src="https://github.com/user-attachments/assets/64f07828-8e13-43c1-ada0-9cec5c113ef7" />

baca_x = baca.iloc[:, 1:3]
baca_x.head()
<img width="1948" height="638" alt="{8DDB2712-A629-49C2-B85D-68437AA1CE0A}" src="https://github.com/user-attachments/assets/20215330-b0cb-429e-91c0-7d8684d63b2b" />

scaler = MinMaxScaler()
x_scaled = scaler.fit_transform(baca_x)
x_scaled
<img width="2037" height="1221" alt="{96599655-EC5B-402E-94DC-45917ADE243F}" src="https://github.com/user-attachments/assets/d17e0553-2c06-47b8-b8e9-1f3e49fc4104" />

kmeans.fit(baca)
<img width="1963" height="248" alt="{C7C4EF21-F954-4E13-9DC9-ACF518931AC4}" src="https://github.com/user-attachments/assets/29e0cad8-047d-4e7c-aa28-b893cbfee28f" />

print(kmeans.labels_)
<img width="1966" height="289" alt="{6762AC84-A010-43FA-B3DB-89C14314E1A1}" src="https://github.com/user-attachments/assets/838202cf-4c4f-40bd-be41-4dfa2a86b117" />

bagian untuk menggatikan kode yg eror bagian 1
# %%
# Accuracy
accuracy_score(y_test, y_pred)

# %%
# Classification report
print(f'Classification Report: \n{classification_report(y_test, y_pred)}')

# %%
# F1 score
print(f"F1 Score : {f1_score(y_test, y_pred)}")
<img width="1931" height="744" alt="{A8859168-B1A8-43A5-8526-1805EBB95192}" src="https://github.com/user-attachments/assets/e754769c-cae3-4e71-aa5b-809f968a9168" />

bagian untuk menggatikan kode yg eror bagian 2
<img width="1963" height="765" alt="{1E46238A-8F54-4DC9-A492-32B7F556D564}" src="https://github.com/user-attachments/assets/dd99b351-6e47-4379-875c-99afb7d9c24c" />

plt.figure(figsize=(8,6))

plt.scatter(
    baca['id_android'],
    baca['speed'],
    c=baca['kluster'],
    cmap='viridis'
)
<img width="1528" height="1091" alt="{525D01D5-9517-4D97-A71D-CDE554A1B41C}" src="https://github.com/user-attachments/assets/96c3fc8b-6897-4591-9e20-81d69b07c6e3" />

plt.scatter(
    kmeans.cluster_centers_[:, 1],   # Frequency
    kmeans.cluster_centers_[:, 2],   # Monetary
    s=200,
    c='red',
    marker='X',
    label='Centroid'
)

plt.xlabel('Frequency')
plt.ylabel('Monetary')
plt.title('K-Means Clustering')
plt.legend()

plt.show()
<img width="1238" height="939" alt="{BEE88DDD-DCBF-40FC-9B4B-9358E34589FE}" src="https://github.com/user-attachments/assets/92704c82-a2e9-4bee-ba6e-1c5aa8be487b" />











