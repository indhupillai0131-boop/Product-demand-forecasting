import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from datetime import datetime, timedelta

# Set page configuration
st.set_page_config(
    page_title="Product Demand Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

# Function to load data
@st.cache_data
def load_data():
    # You would replace this with your actual data loading logic
    # For now, we'll create a DataFrame based on the sample data in the image
    data = pd.DataFrame({
        'Date': ['01-01-2022'] * 25,  # Simplified for demo
        'Store_ID': ['S001'] * 20 + ['S002'] * 5,
        'Product_ID': [f'P00{i:02d}' for i in range(1, 26)],
        'Category': ['Groceries', 'Toys', 'Toys', 'Toys', 'Electronics', 
                    'Groceries', 'Furniture', 'Clothing', 'Electronics', 'Toys',
                    'Furniture', 'Clothing', 'Toys', 'Clothing', 'Clothing',
                    'Electronics', 'Toys', 'Clothing', 'Clothing', 'Toys',
                    'Groceries', 'Clothing', 'Furniture', 'Toys', 'Toys'],
        'Region': ['North', 'South', 'West', 'North', 'East',
                  'South', 'East', 'North', 'West', 'South',
                  'South', 'West', 'South', 'West', 'North',
                  'North', 'West', 'South', 'East', 'East',
                  'South', 'West', 'East', 'West', 'West'],
        'Inventory': [231, 204, 102, 469, 166, 
                     138, 359, 380, 183, 108,
                     258, 66, 96, 193, 379,
                     363, 318, 241, 352, 274,
                     343, 373, 445, 191, 281],
        'Units_Sold': [127, 150, 65, 61, 14,
                      128, 97, 312, 175, 28,
                      150, 24, 42, 12, 369,
                      255, 246, 151, 257, 99,
                      104, 141, 182, 63, 156],
        'Units_Ordered': [55, 66, 51, 164, 135,
                         102, 167, 54, 135, 196,
                         153, 70, 85, 187, 154,
                         69, 177, 47, 186, 166,
                         144, 151, 119, 115, 25],
        'Demand': [135.47, 144.04, 74.02, 62.18, 9.26,
                  139.82, 108.92, 329.73, 174.15, 24.47,
                  152.74, 26.75, 41.46, 6.8, 363.46,
                  255.74, 255.37, 147.27, 267.38, 115.23,
                  112.55, 135.62, 176.31, 54.57, 150.9],
        'Price': [33.5, 63.01, 27.99, 32.72, 73.64,
                76.83, 34.16, 97.99, 20.74, 59.99,
                58.53, 58.25, 43.6, 78.11, 92.99,
                21.9, 21.07, 19.57, 73.28, 30.24,
                32.8, 46.16, 20.46, 26.19, 83.29],
        'Discount': [20, 20, 10, 10, 0,
                    10, 10, 5, 10, 0,
                    10, 20, 0, 0, 15,
                    5, 20, 5, 10, 5,
                    20, 10, 20, 0, 20],
        'Weather': ['Rainy', 'Sunny', 'Sunny', 'Cloudy', 'Sunny',
                   'Sunny', 'Rainy', 'Cloudy', 'Cloudy', 'Rainy',
                   'Sunny', 'Snowy', 'Cloudy', 'Sunny', 'Snowy',
                   'Cloudy', 'Sunny', 'Cloudy', 'Cloudy', 'Cloudy',
                   'Sunny', 'Rainy', 'Snowy', 'Cloudy', 'Rainy'],
        'Holiday': [0, 0, 1, 1, 0,
                   1, 0, 0, 0, 1,
                   1, 0, 0, 0, 0,
                   1, 0, 0, 0, 0,
                   1, 0, 1, 0, 0],
        'Competitor_Price': [29.69, 66.16, 31.32, 34.74, 68.95,
                            79.35, 36.55, 100.09, 17.66, 61.21,
                            61.42, 62.21, 46.31, 80.06, 95.8,
                            20.27, 16.49, 23.13, 77.26, 27.1,
                            30.78, 45.21, 22, 28.06, 80.64],
        'Seasonality': ['Autumn', 'Autumn', 'Summer', 'Autumn', 'Summer',
                       'Winter', 'Winter', 'Spring', 'Autumn', 'Winter',
                       'Spring', 'Spring', 'Spring', 'Spring', 'Winter',
                       'Autumn', 'Winter', 'Autumn', 'Winter', 'Spring',
                       'Spring', 'Winter', 'Spring', 'Autumn', 'Autumn']
    })
    
    # Convert date to datetime
    data['Date'] = pd.to_datetime(data['Date'], format='%d-%m-%Y')
    
    # Create some additional dates to simulate time series data
    # Creating a more realistic dataset with multiple dates
    dates = pd.date_range(start='2022-01-01', end='2022-03-31', freq='D')
    
    # Create a list to hold all records
    records = []
    
    # For each date, create a copy of each product with slightly modified values
    for date in dates:
        for _, row in data.iterrows():
            new_row = row.copy()
            new_row['Date'] = date
            
            # Randomize values slightly to create variation
            random_factor = np.random.uniform(0.8, 1.2)
            new_row['Units_Sold'] = int(new_row['Units_Sold'] * random_factor)
            new_row['Demand'] = new_row['Demand'] * random_factor
            new_row['Inventory'] = max(0, int(new_row['Inventory'] * random_factor))
            
            # Add seasonal variation
            month = date.month
            if month == 1:  # January
                season_factor = 1.0 if new_row['Category'] in ['Clothing', 'Electronics'] else 0.8
            elif month == 2:  # February
                season_factor = 0.9 if new_row['Category'] == 'Toys' else 1.0
            else:  # March
                season_factor = 1.2 if new_row['Category'] == 'Groceries' else 1.0
            
            new_row['Units_Sold'] = int(new_row['Units_Sold'] * season_factor)
            new_row['Demand'] = new_row['Demand'] * season_factor
            
            records.append(new_row)
    
    # Convert records to DataFrame
    expanded_data = pd.DataFrame(records)
    
    # Calculate some derived metrics
    expanded_data['Revenue'] = expanded_data['Units_Sold'] * expanded_data['Price']
    expanded_data['Profit_Margin'] = expanded_data['Price'] - (expanded_data['Price'] * expanded_data['Discount'] / 100)
    expanded_data['Stock_Ratio'] = expanded_data['Units_Sold'] / expanded_data['Inventory']
    expanded_data['Fulfilment_Rate'] = expanded_data['Units_Sold'] / expanded_data['Units_Ordered']
    
    return expanded_data

# Load data
data = load_data()

# Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a Page",
    ["Sales Overview", "Consumer Behavior Clustering", "Demand Forecasting", "Actionable Insights"]
)

# Page 1: Sales Overview
if page == "Sales Overview":
    st.title("📊 Sales Overview Dashboard")
    
    # Date range filter
    st.sidebar.header("Filters")
    date_range = st.sidebar.date_input(
        "Date Range",
        [data['Date'].min(), data['Date'].max()],
        min_value=data['Date'].min(),
        max_value=data['Date'].max()
    )
    
    # Category filter
    categories = ['All'] + sorted(data['Category'].unique().tolist())
    selected_category = st.sidebar.selectbox("Product Category", categories)
    
    # Region filter
    regions = ['All'] + sorted(data['Region'].unique().tolist())
    selected_region = st.sidebar.selectbox("Region", regions)
    
    # Filter data based on selections
    filtered_data = data.copy()
    
    # Filter by date
    filtered_data = filtered_data[(filtered_data['Date'] >= pd.Timestamp(date_range[0])) & 
                                 (filtered_data['Date'] <= pd.Timestamp(date_range[1]))]
    
    # Filter by category
    if selected_category != 'All':
        filtered_data = filtered_data[filtered_data['Category'] == selected_category]
        
    # Filter by region
    if selected_region != 'All':
        filtered_data = filtered_data[filtered_data['Region'] == selected_region]
    
    # KPI metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sales = filtered_data['Units_Sold'].sum()
        st.metric("Total Units Sold", f"{total_sales:,}")
        
    with col2:
        total_revenue = filtered_data['Revenue'].sum()
        st.metric("Total Revenue", f"${total_revenue:,.2f}")
        
    with col3:
        avg_price = filtered_data['Price'].mean()
        st.metric("Average Price", f"${avg_price:.2f}")
        
    with col4:
        fulfillment_rate = filtered_data['Units_Sold'].sum() / filtered_data['Units_Ordered'].sum() * 100
        st.metric("Fulfillment Rate", f"{fulfillment_rate:.1f}%")
    
    # Sales by Category
    st.subheader("Sales by Product Category")
    category_sales = filtered_data.groupby('Category').agg({
        'Units_Sold': 'sum',
        'Revenue': 'sum'
    }).reset_index().sort_values('Revenue', ascending=False)
    
    fig1 = px.bar(
        category_sales,
        x='Category',
        y='Revenue',
        color='Category',
        title="Revenue by Product Category",
        labels={'Revenue': 'Total Revenue ($)'}
    )
    st.plotly_chart(fig1, use_container_width=True)
    
    # Sales by Region
    col1, col2 = st.columns(2)
    
    with col1:
        region_sales = filtered_data.groupby('Region').agg({
            'Units_Sold': 'sum',
            'Revenue': 'sum'
        }).reset_index()
        
        fig2 = px.pie(
            region_sales,
            values='Revenue',
            names='Region',
            title="Revenue by Region",
            hole=0.4
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    with col2:
        # Sales Trend over time
        sales_trend = filtered_data.groupby('Date').agg({
            'Units_Sold': 'sum',
            'Revenue': 'sum'
        }).reset_index()
        
        fig3 = px.line(
            sales_trend,
            x='Date',
            y='Revenue',
            title="Daily Revenue Trend",
            labels={'Revenue': 'Total Revenue ($)', 'Date': 'Date'}
        )
        st.plotly_chart(fig3, use_container_width=True)
    
    # Weather Impact on Sales
    st.subheader("Impact of Weather on Sales")
    weather_impact = filtered_data.groupby('Weather').agg({
        'Units_Sold': 'sum',
        'Revenue': 'sum',
        'Price': 'mean'
    }).reset_index()
    
    fig4 = px.bar(
        weather_impact,
        x='Weather',
        y='Revenue',
        color='Weather',
        title="Revenue by Weather Condition",
        labels={'Revenue': 'Total Revenue ($)'}
    )
    st.plotly_chart(fig4, use_container_width=True)
    
    # Top 10 Products
    st.subheader("Top 10 Products by Revenue")
    top_products = filtered_data.groupby('Product_ID').agg({
        'Units_Sold': 'sum',
        'Revenue': 'sum',
        'Category': 'first'
    }).reset_index().sort_values('Revenue', ascending=False).head(10)
    
    fig5 = px.bar(
        top_products,
        x='Product_ID',
        y='Revenue',
        color='Category',
        title="Top 10 Products by Revenue",
        labels={'Revenue': 'Total Revenue ($)'}
    )
    st.plotly_chart(fig5, use_container_width=True)
    
    # Data table
    st.subheader("Detailed Data")
    st.dataframe(filtered_data)

# Page 2: Consumer Behavior Clustering
elif page == "Consumer Behavior Clustering":
    st.title("🧩 Consumer Behavior Clustering")
    
    st.write("This page segments products based on consumer behavior patterns.")
    
    # Prepare data for clustering
    cluster_data = data.groupby(['Product_ID', 'Category']).agg({
        'Units_Sold': 'mean',
        'Price': 'mean',
        'Discount': 'mean',
        'Demand': 'mean',
        'Stock_Ratio': 'mean',
        'Fulfilment_Rate': 'mean',
        'Holiday': 'mean',  # Proportion of holiday sales
    }).reset_index()
    
    # Select features for clustering
    features = ['Units_Sold', 'Price', 'Discount', 'Demand', 'Stock_Ratio', 'Fulfilment_Rate', 'Holiday']
    X = cluster_data[features].copy()
    
    # Standardize the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Determine optimal number of clusters using elbow method
    st.subheader("Determining Optimal Number of Clusters")
    
    # Elbow Method
    inertia = []
    k_range = range(1, 10)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)
    
    fig_elbow = px.line(
        x=list(k_range),
        y=inertia,
        title="Elbow Method for Optimal k",
        labels={'x': 'Number of Clusters (k)', 'y': 'Inertia'}
    )
    fig_elbow.add_annotation(
        x=4,
        y=inertia[3],
        text="Elbow Point",
        showarrow=True,
        arrowhead=1
    )
    st.plotly_chart(fig_elbow, use_container_width=True)
    
    # Default to 4 clusters but allow user to select
    n_clusters = st.slider("Select Number of Clusters", min_value=2, max_value=8, value=4)
    
    # Perform K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_data['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # Add PCA components to data
    cluster_data['PCA1'] = X_pca[:, 0]
    cluster_data['PCA2'] = X_pca[:, 1]
    
    # Visualize clusters
    st.subheader(f"Product Clusters (k={n_clusters})")
    
    fig_clusters = px.scatter(
        cluster_data,
        x='PCA1',
        y='PCA2',
        color='Cluster',
        hover_data=['Product_ID', 'Category'],
        title="Product Clusters (PCA Visualization)",
        color_continuous_scale=px.colors.qualitative.G10
    )
    st.plotly_chart(fig_clusters, use_container_width=True)
    
    # Analyze cluster characteristics
    st.subheader("Cluster Characteristics")
    
    cluster_profiles = cluster_data.groupby('Cluster').agg({
        'Units_Sold': 'mean',
        'Price': 'mean',
        'Discount': 'mean',
        'Demand': 'mean',
        'Stock_Ratio': 'mean',
        'Fulfilment_Rate': 'mean',
        'Holiday': 'mean',
        'Product_ID': 'count'
    }).reset_index()
    
    cluster_profiles = cluster_profiles.rename(columns={'Product_ID': 'Count'})
    
    # Display cluster profiles
    st.write("Average values for each cluster:")
    st.dataframe(cluster_profiles.round(2))
    
    # Radar chart for cluster comparison
    st.subheader("Cluster Comparison")
    
    # Prepare data for radar chart
    radar_features = ['Units_Sold', 'Price', 'Discount', 'Demand', 'Stock_Ratio', 'Fulfilment_Rate']
    
    # Normalize features for radar chart
    radar_data = cluster_profiles[radar_features].copy()
    for feature in radar_features:
        radar_data[feature] = (radar_data[feature] - radar_data[feature].min()) / (radar_data[feature].max() - radar_data[feature].min())
    
    # Radar chart
    fig_radar = go.Figure()
    
    for i, cluster in enumerate(cluster_profiles['Cluster']):
        fig_radar.add_trace(go.Scatterpolar(
            r=radar_data.iloc[i].values,
            theta=radar_features,
            fill='toself',
            name=f'Cluster {cluster}'
        ))
    
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        title="Cluster Characteristics Comparison"
    )
    
    st.plotly_chart(fig_radar, use_container_width=True)
    
    # Cluster distribution by category
    st.subheader("Cluster Distribution by Category")
    
    cluster_category = cluster_data.groupby(['Category', 'Cluster']).size().reset_index(name='Count')
    
    fig_cat_cluster = px.bar(
        cluster_category,
        x='Category',
        y='Count',
        color='Cluster',
        title="Product Clusters by Category",
        barmode='stack'
    )
    
    st.plotly_chart(fig_cat_cluster, use_container_width=True)
    
    # Products in each cluster
    st.subheader("Products in Each Cluster")
    
    selected_cluster = st.selectbox("Select Cluster", sorted(cluster_data['Cluster'].unique()))
    
    cluster_products = cluster_data[cluster_data['Cluster'] == selected_cluster][['Product_ID', 'Category', 'Units_Sold', 'Price', 'Discount', 'Demand']]
    st.dataframe(cluster_products)
    
    # Cluster naming and interpretation
    st.subheader("Cluster Interpretation")
    
    cluster_interpretations = {
        0: "High-Demand, Premium Products: These products have high demand despite higher prices. They're less sensitive to discounts and perform well during holidays.",
        1: "Budget-Sensitive Products: These products show moderate demand but are very sensitive to price changes and discounts. Sales spike significantly during promotional periods.",
        2: "Everyday Essentials: These products show consistent demand regardless of season or weather. They have a high fulfillment rate and stable inventory turnover.",
        3: "Seasonal Specialties: These products show highly variable demand based on seasonality. They require careful inventory planning around specific seasons."
    }
    
    # Only show interpretations for the clusters we have
    for cluster in sorted(cluster_data['Cluster'].unique()):
        if cluster in cluster_interpretations:
            st.write(f"**Cluster {cluster}**: {cluster_interpretations[cluster]}")

# Page 3: Demand Forecasting
elif page == "Demand Forecasting":
    st.title("📈 Demand Forecasting")
    
    st.write("This page provides demand forecasting for products based on historical data.")
    
    # Product selection
    st.sidebar.header("Forecast Settings")
    
    # Select product category
    categories = sorted(data['Category'].unique().tolist())
    selected_category = st.sidebar.selectbox("Product Category", categories)
    
    # Select product within category
    product_ids = sorted(data[data['Category'] == selected_category]['Product_ID'].unique().tolist())
    selected_product = st.sidebar.selectbox("Product ID", product_ids)
    
    # Forecast period selection
    forecast_period = st.sidebar.slider("Forecast Period (Days)", min_value=7, max_value=90, value=30)
    
    # Filter data for selected product
    product_data = data[data['Product_ID'] == selected_product].copy()
    
    # Display product information
    st.subheader(f"Product Information: {selected_product}")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Category", product_data['Category'].iloc[0])
    
    with col2:
        st.metric("Region", product_data['Region'].iloc[0])
    
    with col3:
        st.metric("Avg. Price", f"${product_data['Price'].mean():.2f}")
    
    # Historical sales trend
    st.subheader("Historical Sales Trend")
    
    # Prepare data for time series plot
    ts_data = product_data.groupby('Date').agg({
        'Units_Sold': 'mean',
        'Demand': 'mean',
        'Price': 'mean',
        'Discount': 'mean'
    }).reset_index()
    
    fig_ts = px.line(
        ts_data,
        x='Date',
        y=['Units_Sold', 'Demand'],
        title=f"Historical Sales Trend for {selected_product}",
        labels={'value': 'Units / Demand', 'Date': 'Date', 'variable': 'Metric'}
    )
    st.plotly_chart(fig_ts, use_container_width=True)
    
    # Prepare data for Prophet forecasting
    prophet_data = ts_data[['Date', 'Units_Sold']].rename(columns={'Date': 'ds', 'Units_Sold': 'y'})
    
    # Train Prophet model
    with st.spinner("Generating forecast..."):
        try:
            model = Prophet(
                yearly_seasonality=False,
                weekly_seasonality=True,
                daily_seasonality=False,
                changepoint_prior_scale=0.1
            )
            
            # Add relevant features
            if 'Discount' in ts_data.columns:
                prophet_data['discount'] = ts_data['Discount']
                model.add_regressor('discount')
            
            # Fit the model
            model.fit(prophet_data)
            
            # Create future dataframe
            future = model.make_future_dataframe(periods=forecast_period)
            
            # Add regressor values for future periods (using last known value)
            if 'discount' in prophet_data.columns:
                future['discount'] = prophet_data['discount'].iloc[-1]
            
            # Make forecast
            forecast = model.predict(future)
            
            # Plot forecast
            st.subheader("Demand Forecast")
            
            fig_forecast = go.Figure()
            
            # Add historical data
            fig_forecast.add_trace(go.Scatter(
                x=prophet_data['ds'],
                y=prophet_data['y'],
                mode='markers+lines',
                name='Historical',
                line=dict(color='blue')
            ))
            
            # Add forecast
            fig_forecast.add_trace(go.Scatter(
                x=forecast['ds'][-forecast_period:],
                y=forecast['yhat'][-forecast_period:],
                mode='lines',
                name='Forecast',
                line=dict(color='red')
            ))
            
            # Add uncertainty intervals
            fig_forecast.add_trace(go.Scatter(
                x=pd.concat([forecast['ds'][-forecast_period:], forecast['ds'][-forecast_period:].iloc[::-1]]),
                y=pd.concat([forecast['yhat_upper'][-forecast_period:], forecast['yhat_lower'][-forecast_period:].iloc[::-1]]),
                fill='toself',
                fillcolor='rgba(255, 0, 0, 0.2)',
                line=dict(color='rgba(255, 0, 0, 0)'),
                name='Confidence Interval'
            ))
            
            fig_forecast.update_layout(
                title=f"Demand Forecast for {selected_product} (Next {forecast_period} Days)",
                xaxis_title="Date",
                yaxis_title="Units Sold",
                legend=dict(x=0, y=1, traceorder="normal"),
                hovermode="x unified"
            )
            
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Forecast components
            st.subheader("Forecast Components")
            
            # Plot forecast components using Prophet's built-in plotting function
            fig_components = model.plot_components(forecast)
            st.pyplot(fig_components)
            
            # Forecast metrics
            st.subheader("Forecast Metrics")
            
            # Calculate forecast summary - Fixed the KeyError issue here!
            # Check if 'trend' exists in forecast columns and use a safer approach
            first_trend = forecast['trend'].iloc[0] if 'trend' in forecast.columns else 0
            last_trend = forecast['trend'].iloc[-1] if 'trend' in forecast.columns else 0
            
            forecast_summary = {
                'Total Forecast Sales': int(forecast['yhat'][-forecast_period:].sum()),
                'Average Daily Sales': round(forecast['yhat'][-forecast_period:].mean(), 2),
                'Peak Sales Day': forecast.iloc[forecast['yhat'].argmax()]['ds'].strftime('%Y-%m-%d'),
                'Lowest Sales Day': forecast.iloc[forecast['yhat'][-forecast_period:].argmin()]['ds'].strftime('%Y-%m-%d'),
                'Forecast Trend': 'Increasing' if last_trend > first_trend else 'Decreasing'
            }
            
            # Display metrics
            col1, col2 = st.columns(2)
            
            with col1:
                for key, value in list(forecast_summary.items())[:3]:
                    st.metric(key, value)
            
            with col2:
                for key, value in list(forecast_summary.items())[3:]:
                    st.metric(key, value)
            
            # Forecast table
            st.subheader("Detailed Forecast")
            
            forecast_table = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']][-forecast_period:]
            forecast_table.columns = ['Date', 'Forecast', 'Lower Bound', 'Upper Bound']
            forecast_table = forecast_table.round(2)
            
            st.dataframe(forecast_table)
            
            # Inventory recommendations
            st.subheader("Inventory Recommendations")
            
            # Calculate required inventory based on forecast
            total_forecast = forecast['yhat'][-forecast_period:].sum()
            safety_stock = forecast['yhat_upper'][-forecast_period:].sum() - total_forecast
            
            st.write(f"**Recommended Order Quantity:** {int(total_forecast)} units")
            st.write(f"**Recommended Safety Stock:** {int(safety_stock)} units")
            st.write(f"**Total Inventory Needed:** {int(total_forecast + safety_stock)} units")
            
            # Current inventory status
            current_inventory = product_data['Inventory'].iloc[-1]
            st.write(f"**Current Inventory:** {current_inventory} units")
            
            if current_inventory < (total_forecast + safety_stock):
                st.warning(f"⚠️ Inventory shortage projected. Order {int(total_forecast + safety_stock - current_inventory)} additional units.")
            else:
                st.success(f"✅ Current inventory is sufficient to meet projected demand.")
                
        except Exception as e:
            st.error(f"Error generating forecast: {e}")
            st.info("Try selecting a different product or adjusting the forecast period.")

# Page 4: Actionable Insights
else:
    st.title("💡 Actionable Insights")
    
    st.write("This page provides actionable business insights based on the analysis.")
    
    # Overall performance metrics
    st.subheader("Overall Performance Summary")
    
    # Calculate key metrics
    total_products = data['Product_ID'].nunique()
    total_sales = data['Units_Sold'].sum()
    total_revenue = data['Revenue'].sum()
    avg_margin = (data['Price'] - (data['Price'] * data['Discount'] / 100)).mean()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Products", total_products)
    
    with col2:
        st.metric("Total Sales", f"{total_sales:,}")
    
    with col3:
        st.metric("Total Revenue", f"${total_revenue:,.2f}")
    
    with col4:
        st.metric("Avg. Profit Margin", f"${avg_margin:.2f}")
    
    # Top-performing categories
    st.subheader("Top-Performing Categories")
    
    category_performance = data.groupby('Category').agg({
        'Units_Sold': 'sum',
        'Revenue': 'sum',
        'Product_ID': 'nunique'
    }).reset_index().sort_values('Revenue', ascending=False)