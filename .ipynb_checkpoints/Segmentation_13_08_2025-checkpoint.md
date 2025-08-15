# Segmentation RFM des Clients - Projet Complet

## 📋 Vue d'ensemble du projet

La segmentation RFM est une technique marketing qui analyse le comportement d'achat des clients selon trois dimensions :
- **Recency (R)** : Depuis quand le client n'a pas acheté
- **Frequency (F)** : Fréquence d'achat du client  
- **Monetary (M)** : Montant total dépensé par le client

## 🎯 Objectifs
- Identifier les segments de clients les plus rentables
- Adapter les stratégies marketing selon chaque segment
- Optimiser la rétention et l'acquisition client

## 📊 Dataset recommandé

**Dataset Kaggle : "Online Retail"**
- URL : https://www.kaggle.com/datasets/hellbuoy/online-retail-customer-segmentation
- Contient : transactions e-commerce avec InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country

## 🛠️ Étapes du projet

### Étape 1 : Installation des bibliothèques

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Pour l'analyse RFM
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import plotly.express as px
import plotly.graph_objects as go
```

### Étape 2 : Chargement et exploration des données

```python
# Chargement du dataset
df = pd.read_csv('online_retail.csv', encoding='latin-1')

# Exploration initiale
print("Shape du dataset:", df.shape)
print("\nPremières lignes:")
print(df.head())

print("\nInformations sur les colonnes:")
print(df.info())

print("\nValeurs manquantes:")
print(df.isnull().sum())

print("\nStatistiques descriptives:")
print(df.describe())
```

### Étape 3 : Nettoyage des données

```python
# Nettoyage des données
print("Données avant nettoyage:", df.shape[0])

# Supprimer les lignes avec CustomerID manquant
df = df[df['CustomerID'].notna()]
print("Après suppression des CustomerID manquants:", df.shape[0])

# Supprimer les quantités négatives (retours)
df = df[df['Quantity'] > 0]
print("Après suppression des quantités négatives:", df.shape[0])

# Supprimer les prix unitaires négatifs ou nuls
df = df[df['UnitPrice'] > 0]
print("Après suppression des prix invalides:", df.shape[0])

# Conversion de InvoiceDate en datetime
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Création de la colonne Total (Montant de la transaction)
df['Total'] = df['Quantity'] * df['UnitPrice']

print("\nDonnées après nettoyage:")
print(df.head())
```

### Étape 4 : Calcul des métriques RFM

```python
# Définir la date de référence (lendemain de la dernière transaction)
reference_date = df['InvoiceDate'].max() + timedelta(days=1)
print("Date de référence:", reference_date.date())

# Calcul des métriques RFM par client
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency
    'InvoiceNo': 'nunique',  # Frequency 
    'Total': 'sum'  # Monetary
}).reset_index()

# Renommer les colonnes
rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

print("Métriques RFM calculées:")
print(rfm.head())
print("\nStatistiques RFM:")
print(rfm.describe())
```

### Étape 5 : Scoring RFM (Méthode des quintiles)

```python
# Fonction pour assigner les scores RFM (1-5)
def rfm_score(df, column, ascending=False):
    return pd.qcut(df[column], q=5, labels=[1,2,3,4,5], duplicates='drop').astype(int)

# Attribution des scores (attention : Recency inverse - plus faible = meilleur)
rfm['R_Score'] = rfm_score(rfm, 'Recency', ascending=True)  # Plus récent = meilleur score
rfm['F_Score'] = rfm_score(rfm, 'Frequency', ascending=False)  # Plus fréquent = meilleur score
rfm['M_Score'] = rfm_score(rfm, 'Monetary', ascending=False)  # Plus de dépenses = meilleur score

# Score RFM combiné
rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)

print("Données avec scores RFM:")
print(rfm.head(10))
```

### Étape 6 : Segmentation des clients

```python
# Définition des segments basés sur les scores RFM
def segment_customers(row):
    if row['RFM_Score'] in ['555', '554', '544', '545', '454', '455', '445']:
        return 'Champions'
    elif row['RFM_Score'] in ['543', '444', '435', '355', '354', '345', '344', '335']:
        return 'Loyal Customers'
    elif row['RFM_Score'] in ['553', '551', '552', '541', '542', '533', '532', '531', '452', '451']:
        return 'Potential Loyalists'
    elif row['RFM_Score'] in ['512', '511', '422', '421', '412', '411', '311']:
        return 'New Customers'
    elif row['RFM_Score'] in ['155', '154', '144', '214', '215', '115', '114']:
        return 'At Risk'
    elif row['RFM_Score'] in ['155', '254', '245', '253', '252', '243', '242', '235', '234', '225', '224', '153', '152']:
        return 'Cannot Lose Them'
    elif row['RFM_Score'] in ['331', '321', '312', '231', '241', '221']:
        return 'Hibernating'
    else:
        return 'Lost'

# Application de la segmentation
rfm['Segment'] = rfm.apply(segment_customers, axis=1)

print("Distribution des segments:")
print(rfm['Segment'].value_counts())

# Statistiques par segment
segment_stats = rfm.groupby('Segment').agg({
    'Recency': 'mean',
    'Frequency': 'mean', 
    'Monetary': 'mean'
}).round(2)

print("\nStatistiques moyennes par segment:")
print(segment_stats)
```

### Étape 7 : Visualisations

```python
# Configuration des graphiques
plt.style.use('default')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Distribution des segments
segment_counts = rfm['Segment'].value_counts()
axes[0,0].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%')
axes[0,0].set_title('Distribution des Segments Clients')

# 2. Heatmap des corrélations RFM
correlation_matrix = rfm[['Recency', 'Frequency', 'Monetary']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0,1])
axes[0,1].set_title('Corrélations entre Recency, Frequency, Monetary')

# 3. Boxplot Monetary par segment
sns.boxplot(data=rfm, x='Segment', y='Monetary', ax=axes[1,0])
axes[1,0].set_title('Distribution Monetary par Segment')
axes[1,0].tick_params(axis='x', rotation=45)

# 4. Scatter plot R vs F coloré par segment
scatter = axes[1,1].scatter(rfm['Recency'], rfm['Frequency'], 
                           c=rfm['Monetary'], cmap='viridis', alpha=0.6)
axes[1,1].set_xlabel('Recency (jours)')
axes[1,1].set_ylabel('Frequency')
axes[1,1].set_title('Recency vs Frequency (couleur = Monetary)')
plt.colorbar(scatter, ax=axes[1,1])

plt.tight_layout()
plt.show()

# Graphique 3D interactif avec Plotly
fig_3d = px.scatter_3d(rfm, x='Recency', y='Frequency', z='Monetary',
                       color='Segment', 
                       title='Visualisation 3D des Segments RFM',
                       hover_data=['CustomerID'])
fig_3d.show()
```

### Étape 8 : Analyse par segment et recommandations

```python
# Analyse détaillée par segment
def analyze_segment(segment_name):
    segment_data = rfm[rfm['Segment'] == segment_name]
    
    print(f"\n{'='*50}")
    print(f"ANALYSE DU SEGMENT: {segment_name}")
    print(f"{'='*50}")
    
    print(f"Nombre de clients: {len(segment_data)}")
    print(f"Pourcentage du total: {len(segment_data)/len(rfm)*100:.1f}%")
    
    print(f"\nMétriques moyennes:")
    print(f"- Recency: {segment_data['Recency'].mean():.1f} jours")
    print(f"- Frequency: {segment_data['Frequency'].mean():.1f} commandes")
    print(f"- Monetary: ${segment_data['Monetary'].mean():.2f}")
    
    print(f"\nValeur totale du segment: ${segment_data['Monetary'].sum():.2f}")
    print(f"Valeur moyenne par client: ${segment_data['Monetary'].mean():.2f}")

# Analyser chaque segment
for segment in rfm['Segment'].unique():
    analyze_segment(segment)

# Recommandations stratégiques
print(f"\n{'='*60}")
print("RECOMMANDATIONS STRATÉGIQUES PAR SEGMENT")
print(f"{'='*60}")

recommendations = {
    'Champions': "🏆 Récompensez-les! Offres VIP, programme de parrainage, produits en avant-première",
    'Loyal Customers': "❤️ Maintenez la relation. Offres de fidélité, recommandations personnalisées", 
    'Potential Loyalists': "⬆️ Augmentez l'engagement. Offres ciblées pour augmenter la fréquence",
    'New Customers': "🆕 Programmes d'accueil, éducation produit, support client renforcé",
    'At Risk': "⚠️ Campagnes de réactivation urgentes, enquêtes de satisfaction, offres spéciales",
    'Cannot Lose Them': "🚨 Intervention personnalisée, contact direct, offres très attractives",
    'Hibernating': "😴 Campagnes de réveil, rappel de la valeur, offres de retour",
    'Lost': "💔 Campagnes de reconquête agressives ou accepter la perte"
}

for segment, recommendation in recommendations.items():
    if segment in rfm['Segment'].values:
        print(f"\n{segment}:")
        print(f"  {recommendation}")
```

### Étape 9 : Segmentation avec Machine Learning (K-Means)

```python
# Préparation des données pour K-Means
rfm_scaled = rfm[['Recency', 'Frequency', 'Monetary']].copy()

# Standardisation des données
scaler = StandardScaler()
rfm_scaled_array = scaler.fit_transform(rfm_scaled)

# Détermination du nombre optimal de clusters (méthode du coude)
inertias = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(rfm_scaled_array)
    inertias.append(kmeans.inertia_)

# Graphique du coude
plt.figure(figsize=(10, 6))
plt.plot(k_range, inertias, 'bo-')
plt.xlabel('Nombre de clusters (k)')
plt.ylabel('Inertie')
plt.title('Méthode du coude pour déterminer le nombre optimal de clusters')
plt.grid(True)
plt.show()

# Application K-Means avec k=5
kmeans = KMeans(n_clusters=5, random_state=42)
rfm['Cluster_ML'] = kmeans.fit_predict(rfm_scaled_array)

# Analyse des clusters ML
cluster_analysis = rfm.groupby('Cluster_ML').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean',
    'CustomerID': 'count'
}).round(2)

cluster_analysis.columns = ['Recency_Moy', 'Frequency_Moy', 'Monetary_Moy', 'Nb_Clients']
print("Analyse des clusters par Machine Learning:")
print(cluster_analysis)
```

### Étape 10 : Export et sauvegarde des résultats

```python
# Sauvegarde des résultats
rfm_final = rfm.copy()

# Export en CSV
rfm_final.to_csv('rfm_segmentation_results.csv', index=False)
print("Résultats exportés dans 'rfm_segmentation_results.csv'")

# Export des statistiques par segment
segment_summary = rfm.groupby('Segment').agg({
    'CustomerID': 'count',
    'Recency': 'mean',
    'Frequency': 'mean', 
    'Monetary': ['mean', 'sum']
}).round(2)

segment_summary.to_csv('segment_summary.csv')
print("Résumé des segments exporté dans 'segment_summary.csv'")

# Affichage du résumé final
print(f"\n{'='*60}")
print("RÉSUMÉ DU PROJET RFM")
print(f"{'='*60}")
print(f"Nombre total de clients analysés: {len(rfm):,}")
print(f"Période d'analyse: {df['InvoiceDate'].min().date()} à {df['InvoiceDate'].max().date()}")
print(f"Chiffre d'affaires total: ${df['Total'].sum():,.2f}")
print(f"Nombre de segments identifiés: {rfm['Segment'].nunique()}")

print(f"\nTOP 3 des segments les plus rentables:")
top_segments = rfm.groupby('Segment')['Monetary'].sum().sort_values(ascending=False).head(3)
for i, (segment, value) in enumerate(top_segments.items(), 1):
    print(f"{i}. {segment}: ${value:,.2f}")
```

## 🎯 Livrables du projet

1. **Dataset nettoyé** avec métriques RFM calculées
2. **Segmentation des clients** en 8 catégories principales
3. **Visualisations interactives** pour explorer les segments
4. **Recommandations stratégiques** pour chaque segment
5. **Modèle de Machine Learning** pour validation
6. **Dashboard de suivi** des métriques clés

## 📈 Métriques de succès

- **Précision de segmentation** : validation croisée des méthodes
- **Actionabilité** : recommandations concrètes par segment  
- **ROI potentiel** : estimation de l'impact business
- **Facilité d'implémentation** : intégration dans les processus existants

## 🔄 Maintenance et suivi

1. **Mise à jour mensuelle** des scores RFM
2. **Monitoring des migrations** entre segments
3. **A/B testing** des recommandations
4. **Optimisation continue** des seuils de segmentation

## 📚 Ressources additionnelles

- Documentation RFM : analyse comportementale avancée
- Intégration CRM : automatisation des campagnes
- Prédiction de churn : extension du modèle RFM
- Personnalisation produits : recommandations basées sur les segments