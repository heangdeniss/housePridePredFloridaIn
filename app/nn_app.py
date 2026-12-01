import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'

# Set page config
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed"
)


@st.cache_resource
def load_model():
    """Load model weights and compute price statistics from training data."""
    model = joblib.load(DATA_DIR / 'housePridePredFlorida.joblib')
    stats = joblib.load(DATA_DIR / 'training_stats.joblib')

    # Replicate notebook data cleaning to get price statistics
    df = pd.read_csv(DATA_DIR / 'redfin_properties_all_cities.csv')

    def _clean_price(p):
        if pd.isna(p): return np.nan
        try: return float(str(p).replace('$', '').replace(',', '').strip())
        except: return np.nan

    def _clean_num(v):
        if pd.isna(v): return np.nan
        m = re.search(r'\d+\.?\d*', str(v))
        return float(m.group()) if m else np.nan

    df['Price'] = df['Price'].apply(_clean_price)
    df['Beds']  = df['Beds'].apply(_clean_num)
    df['Baths'] = df['Baths'].apply(_clean_num)
    df['Sqft']  = df['Sqft'].apply(_clean_num)
    df.dropna(subset=['Price', 'Beds', 'Baths', 'Sqft'], inplace=True)

    # Remove outliers (IQR) – mirrors notebook Cell 17
    for col in ['Price', 'Sqft']:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]
    df = df[(df['Beds'] <= 10) & (df['Baths'] <= 8)]

    prices = df['Price'].values
    threshold = float(np.median(prices))
    above = prices[prices > threshold]
    below = prices[prices <= threshold]

    return {
        'model': model,
        'stats': stats,
        'price_threshold': threshold,
        'mean_above': float(above.mean()),
        'mean_below': float(below.mean()),
        'std_above':  float(above.std()),
        'std_below':  float(below.std()),
    }


def _run_model(beds, baths, sqft):
    """Forward pass through the sigmoid neural net. Returns (price, probability)."""
    data = load_model()
    model = data['model']
    stats = data['stats']

    mean_t = torch.tensor(stats['mean'].values, dtype=torch.float32)
    std_t  = torch.tensor(stats['std'].values,  dtype=torch.float32)
    X = torch.tensor([[float(beds), float(baths), float(sqft)]])
    X_norm = (X - mean_t) / std_t

    with torch.no_grad():
        A1   = torch.sigmoid(X_norm @ model['W1'] + model['b1'])
        A2   = torch.sigmoid(A1     @ model['W2'] + model['b2'])
        prob = torch.sigmoid(A2     @ model['W3'] + model['b3']).item()

    # Convert probability to price estimate (mirrors notebook Cell 47 approach)
    if prob >= 0.5:
        confidence_factor = (prob - 0.5) * 2
        price = data['mean_above'] + (confidence_factor - 0.5) * data['std_above'] * 0.5
    else:
        confidence_factor = prob * 2
        price = data['mean_below'] + (confidence_factor - 0.5) * data['std_below'] * 0.5

    return round(max(30000.0, price), 0), prob


def predict_house_price(beds, baths, sqft):
    """Return predicted price using the trained NN model."""
    try:
        price, _ = _run_model(beds, baths, sqft)
        return price
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

def get_price_range(beds, baths, sqft):
    """
    Calculate price range using the model's class std as uncertainty.
    Returns: (min_price, max_price, predicted_price)
    """
    try:
        price, prob = _run_model(beds, baths, sqft)
        data = load_model()
        # Use the within-class standard deviation as the natural spread
        class_std = data['std_above'] if prob >= 0.5 else data['std_below']
        half_range = class_std * 0.5
        min_price = max(30000.0, price - half_range)
        max_price = price + half_range
        return round(min_price, 0), round(max_price, 0), price
    except Exception as e:
        st.error(f"Range error: {e}")
        return None, None, None

def get_market_price_categories():
    """Define ultra-luxury market price range categories"""
    return {
        "Budget": {
            "min": 0, "max": 150000, 
            "icon": "🏠", "color": "#74b9ff", 
            "desc": "Starter homes, condos, first-time buyer market",
            "luxury_level": 1,
            "features": ["Basic finishes", "Standard appliances", "Community amenities"]
        },
        "Affordable": {
            "min": 150000, "max": 300000, 
            "icon": "🏡", "color": "#55a3ff", 
            "desc": "Family homes, townhouses, suburban living",
            "luxury_level": 2,
            "features": ["Updated kitchens", "Hardwood floors", "2-car garage"]
        },
        "Mid-Range": {
            "min": 300000, "max": 500000, 
            "icon": "🏘️", "color": "#fdcb6e", 
            "desc": "Quality suburban homes, good school districts",
            "luxury_level": 3,
            "features": ["Granite counters", "Master suite", "Landscaped yard"]
        },
        "Premium": {
            "min": 500000, "max": 800000, 
            "icon": "🏛️", "color": "#a29bfe", 
            "desc": "Upscale homes, premium locations, luxury finishes",
            "luxury_level": 4,
            "features": ["Chef's kitchen", "Walk-in closets", "High-end appliances"]
        },
        "Luxury": {
            "min": 800000, "max": 1500000, 
            "icon": "🏰", "color": "#fd79a8", 
            "desc": "Luxury homes, exclusive neighborhoods, custom features",
            "luxury_level": 5,
            "features": ["Marble bathrooms", "Wine cellar", "Smart home tech"]
        },
        "Ultra-Luxury": {
            "min": 1500000, "max": float('inf'), 
            "icon": "💎", "color": "#FFD700", 
            "desc": "Mansions, estates, ultra-premium locations",
            "luxury_level": 6,
            "features": ["Private elevators", "Home theater", "Infinity pool", "Guest house"]
        }
    }

def categorize_price(price):
    """Categorize price into market segments"""
    categories = get_market_price_categories()
    
    for category_name, details in categories.items():
        if details["min"] <= price < details["max"]:
            return category_name, details
    
    return "Ultra-Luxury", categories["Ultra-Luxury"]

def create_luxury_price_range_chart(min_price, max_price, predicted_price):
    """Create a vintage-styled luxury price range visualization"""
    fig = go.Figure()
    
    # Create vintage gradient background
    fig.add_shape(
        type="rect",
        x0=min_price, y0=0.8, x1=max_price, y1=1.2,
        fillcolor="rgba(139, 69, 19, 0.2)",
        line=dict(color="rgba(139, 69, 19, 0.6)", width=3),
        layer="below"
    )
    
    # Add vintage range bar
    fig.add_trace(go.Scatter(
        x=[min_price, max_price],
        y=[1, 1],
        mode='lines',
        line=dict(
            color='rgba(218, 165, 32, 0.9)', 
            width=20,
        ),
        name='Price Range',
        showlegend=False
    ))
    
    # Add predicted price marker with vintage styling
    fig.add_trace(go.Scatter(
        x=[predicted_price],
        y=[1],
        mode='markers',
        marker=dict(
            size=35, 
            color='#DAA520',
            symbol='diamond',
            line=dict(width=4, color='#8B4513')
        ),
        name='Predicted Price',
        showlegend=False
    ))
    
    # Add range markers with vintage styling
    fig.add_trace(go.Scatter(
        x=[min_price, max_price],
        y=[1, 1],
        mode='markers',
        marker=dict(
            size=25, 
            color='#8B4513', 
            symbol='line-ns',
            line=dict(width=3, color='#5D4037')
        ),
        name='Range Bounds',
        showlegend=False
    ))
    
    # Vintage annotations
    fig.add_annotation(
        x=min_price,
        y=1.3,
        text=f"<b>MINIMUM</b><br>${min_price:,.0f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#8B4513",
        arrowwidth=3,
        bgcolor="rgba(245, 230, 211, 0.95)",
        bordercolor="#8B4513",
        borderwidth=2,
        font=dict(color="#2F1B14", size=12, family="Playfair Display"),
        align="center"
    )
    
    fig.add_annotation(
        x=max_price,
        y=1.3,
        text=f"<b>MAXIMUM</b><br>${max_price:,.0f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#8B4513",
        arrowwidth=3,
        bgcolor="rgba(245, 230, 211, 0.95)",
        bordercolor="#8B4513",
        borderwidth=2,
        font=dict(color="#2F1B14", size=12, family="Playfair Display"),
        align="center"
    )
    
    fig.add_annotation(
        x=predicted_price,
        y=0.7,
        text=f"<b>ESTIMATED VALUE</b><br>${predicted_price:,.0f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#DAA520",
        arrowwidth=4,
        bgcolor="rgba(218, 165, 32, 0.95)",
        bordercolor="#DAA520",
        borderwidth=3,
        font=dict(color="#2F1B14", size=14, family="Playfair Display", weight="bold"),
        align="center"
    )
    
    # Update layout with vintage theme
    fig.update_layout(
        title={
            'text': "🏛️ Estate Value Assessment",
            'x': 0.5,
            'font': {'size': 24, 'color': '#2F1B14', 'family': 'Playfair Display'}
        },
        xaxis=dict(
            title="Price Range ($)",
            title_font=dict(size=16, color='#2F1B14', family='Old Standard TT'),
            tickfont=dict(size=12, color='#2F1B14'),
            tickformat='$,.0f',
            range=[min_price * 0.85, max_price * 1.15],
            gridcolor='rgba(139, 69, 19, 0.3)',
            zerolinecolor='rgba(139, 69, 19, 0.4)'
        ),
        yaxis=dict(
            showticklabels=False,
            range=[0.4, 1.6],
            gridcolor='rgba(139, 69, 19, 0.2)'
        ),
        height=350,
        margin=dict(t=80, b=60, l=60, r=60),
        paper_bgcolor='rgba(245, 230, 211, 0.8)',
        plot_bgcolor='rgba(245, 230, 211, 0.5)',
        font=dict(family="Crimson Text", color="#2F1B14")
    )
    
    return fig

def create_luxury_market_categories_chart(predicted_price):
    """Create a vintage-styled luxury market categories visualization"""
    categories = get_market_price_categories()
    
    # Vintage color palette for market categories
    vintage_colors = {
        'Budget': '#8D6E63',
        'Affordable': '#A0522D', 
        'Mid-Range': '#CD853F',
        'Premium': '#DAA520',
        'Luxury': '#FFD700',
        'Ultra-Luxury': '#FFA500'
    }
    
    category_names = []
    price_ranges = []
    colors = []
    is_current = []
    luxury_levels = []
    
    current_category, _ = categorize_price(predicted_price)
    
    for name, details in categories.items():
        category_names.append(f"{details['icon']} {name}")
        max_val = details['max'] if details['max'] != float('inf') else 3000000
        price_ranges.append(max_val - details['min'])
        colors.append(vintage_colors.get(name, details['color']))
        is_current.append(name == current_category)
        luxury_levels.append(details['luxury_level'])
    
    # Create vintage text labels
    text_labels = []
    for details in categories.values():
        if details['max'] == float('inf'):
            text_labels.append(f"<b>${details['min']:,.0f}+</b><br><i>Level {details['luxury_level']}</i>")
        else:
            text_labels.append(f"<b>${details['min']:,.0f} - ${details['max']:,.0f}</b><br><i>Level {details['luxury_level']}</i>")
    
    fig = go.Figure()
    
    # Add vintage bars with classic styling
    for i, (name, price_range, color, current) in enumerate(zip(category_names, price_ranges, colors, is_current)):
        opacity = 1.0 if current else 0.7
        fig.add_trace(go.Bar(
            y=[name],
            x=[price_range],
            orientation='h',
            marker=dict(
                color=color,
                opacity=opacity,
                line=dict(
                    color='#8B4513' if current else '#5D4037',
                    width=3 if current else 2
                )
            ),
            text=text_labels[i],
            textposition='auto',
            textfont=dict(
                color='#2F1B14' if color in ['#DAA520', '#FFD700', '#FFA500'] else '#F5E6D3',
                size=11,
                family='Old Standard TT'
            ),
            name=name,
            showlegend=False,
            hovertemplate=f"<b>{name}</b><br>Range: {text_labels[i]}<br>Level: {luxury_levels[i]}<extra></extra>"
        ))
    
    # Add predicted price line with vintage styling
    fig.add_vline(
        x=predicted_price,
        line_dash="solid",
        line_color="#DAA520",
        line_width=4,
        annotation_text=f"<b>Your Estate</b><br>${predicted_price:,.0f}",
        annotation_position="top",
        annotation_font=dict(
            size=14,
            color="#2F1B14",
            family="Playfair Display",
            weight="bold"
        ),
        annotation_bgcolor="rgba(245, 230, 211, 0.95)",
        annotation_bordercolor="#8B4513",
        annotation_borderwidth=3
    )
    
    # Update layout with vintage theme
    fig.update_layout(
        title={
            'text': "🏛️ Estate Market Classifications",
            'x': 0.5,
            'font': {'size': 24, 'color': '#2F1B14', 'family': 'Playfair Display'}
        },
        xaxis=dict(
            title="Price Range ($)",
            title_font=dict(size=16, color='#2F1B14', family='Old Standard TT'),
            tickfont=dict(size=12, color='#2F1B14'),
            tickformat='$,.0f',
            gridcolor='rgba(139, 69, 19, 0.3)',
            zerolinecolor='rgba(139, 69, 19, 0.4)'
        ),
        yaxis=dict(
            title_font=dict(size=16, color='#2F1B14', family='Old Standard TT'),
            tickfont=dict(size=12, color='#2F1B14'),
            gridcolor='rgba(139, 69, 19, 0.2)'
        ),
        height=450,
        margin=dict(t=80, b=60, l=150, r=60),
        paper_bgcolor='rgba(245, 230, 211, 0.8)',
        plot_bgcolor='rgba(245, 230, 211, 0.5)',
        font=dict(family="Crimson Text", color="#2F1B14"),
        showlegend=False
    )
    
    return fig

def get_property_category(price):
    """Categorize property based on price"""
    if price < 150000:
        return "🏠 Starter Home", "blue"
    elif price < 300000:
        return "🏡 Family Home", "green"
    elif price < 600000:
        return "🏘️ Premium Home", "orange"
    elif price < 1000000:
        return "🏛️ Luxury Home", "purple"
    else:
        return "🏰 Estate/Mansion", "red"

def create_comparison_chart(beds, baths, sqft, predicted_price):
    """Create vintage-styled comparison chart with similar properties"""
    
    comparisons = [
        {'Property': 'Your Estate', 'Price': predicted_price, 'Type': 'Target'},
        {'Property': 'Similar -1 Bed', 'Price': predict_house_price(max(1, beds-1), baths, sqft), 'Type': 'Comparison'},
        {'Property': 'Similar +1 Bed', 'Price': predict_house_price(beds+1, baths, sqft), 'Type': 'Comparison'},
        {'Property': 'Similar -0.5 Bath', 'Price': predict_house_price(beds, max(1, baths-0.5), sqft), 'Type': 'Comparison'},
        {'Property': 'Similar +0.5 Bath', 'Price': predict_house_price(beds, baths+0.5, sqft), 'Type': 'Comparison'},
        {'Property': 'Similar -300 sqft', 'Price': predict_house_price(beds, baths, max(400, sqft-300)), 'Type': 'Comparison'},
        {'Property': 'Similar +300 sqft', 'Price': predict_house_price(beds, baths, sqft+300), 'Type': 'Comparison'}
    ]
    
    df = pd.DataFrame(comparisons)
    
    # Create vintage color scheme
    colors = ['#DAA520' if x == 'Target' else '#8B4513' for x in df['Type']]
    
    fig = go.Figure(data=[
        go.Bar(
            x=df['Property'],
            y=df['Price'],
            marker=dict(
                color=colors,
                line=dict(color='#5D4037', width=2),
                opacity=0.9
            ),
            text=[f'${x:,.0f}' for x in df['Price']],
            textposition='auto',
            textfont=dict(
                color='#2F1B14',
                size=11,
                family='Old Standard TT',
                weight='bold'
            ),
            hovertemplate='<b>%{x}</b><br>Price: %{text}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title={
            'text': "🏛️ Estate Price Comparisons",
            'x': 0.5,
            'font': {'size': 20, 'color': '#2F1B14', 'family': 'Playfair Display'}
        },
        xaxis=dict(
            title="Property Type",
            title_font=dict(size=14, color='#2F1B14', family='Old Standard TT'),
            tickfont=dict(size=11, color='#2F1B14'),
            tickangle=45,
            gridcolor='rgba(139, 69, 19, 0.2)'
        ),
        yaxis=dict(
            title="Estimated Price ($)",
            title_font=dict(size=14, color='#2F1B14', family='Old Standard TT'),
            tickfont=dict(size=11, color='#2F1B14'),
            tickformat='$,.0f',
            gridcolor='rgba(139, 69, 19, 0.3)',
            zerolinecolor='rgba(139, 69, 19, 0.4)'
        ),
        height=400,
        margin=dict(t=60, b=100, l=80, r=40),
        paper_bgcolor='rgba(245, 230, 211, 0.8)',
        plot_bgcolor='rgba(245, 230, 211, 0.5)',
        font=dict(family="Crimson Text", color="#2F1B14"),
        showlegend=False
    )
    
    return fig

def create_feature_impact_chart(beds, baths, sqft):
    """Show vintage-styled impact of each feature on price"""
    
    # Calculate baseline (minimum features)
    baseline_price = predict_house_price(1, 1, 600)
    
    # Calculate individual impacts
    bed_impact = predict_house_price(beds, 1, 600) - baseline_price
    bath_impact = predict_house_price(1, baths, 600) - baseline_price
    sqft_impact = predict_house_price(1, 1, sqft) - baseline_price
    
    features = ['🛏️ Bedrooms', '🚿 Bathrooms', '📐 Square Footage']
    impacts = [bed_impact, bath_impact, sqft_impact]
    
    # Vintage color gradient based on impact value
    vintage_colors = []
    for impact in impacts:
        if impact < 0:
            vintage_colors.append('#8D6E63')  # Brown for negative
        elif impact < 50000:
            vintage_colors.append('#A0522D')  # Saddle brown
        elif impact < 100000:
            vintage_colors.append('#CD853F')  # Peru
        else:
            vintage_colors.append('#DAA520')  # Goldenrod
    
    fig = go.Figure(data=[
        go.Bar(
            x=features,
            y=impacts,
            marker=dict(
                color=vintage_colors,
                line=dict(color='#5D4037', width=2),
                opacity=0.9
            ),
            text=[f'${x:,.0f}' for x in impacts],
            textposition='auto',
            textfont=dict(
                color='#F5E6D3',
                size=12,
                family='Old Standard TT',
                weight='bold'
            ),
            hovertemplate='<b>%{x}</b><br>Impact: %{text}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title={
            'text': "🏛️ Feature Value Impact Analysis",
            'x': 0.5,
            'font': {'size': 20, 'color': '#2F1B14', 'family': 'Playfair Display'}
        },
        xaxis=dict(
            title="Property Features",
            title_font=dict(size=14, color='#2F1B14', family='Old Standard TT'),
            tickfont=dict(size=12, color='#2F1B14'),
            gridcolor='rgba(139, 69, 19, 0.2)'
        ),
        yaxis=dict(
            title="Price Impact ($)",
            title_font=dict(size=14, color='#2F1B14', family='Old Standard TT'),
            tickfont=dict(size=11, color='#2F1B14'),
            tickformat='$,.0f',
            gridcolor='rgba(139, 69, 19, 0.3)',
            zerolinecolor='rgba(139, 69, 19, 0.4)'
        ),
        height=400,
        margin=dict(t=60, b=60, l=80, r=40),
        paper_bgcolor='rgba(245, 230, 211, 0.8)',
        plot_bgcolor='rgba(245, 230, 211, 0.5)',
        font=dict(family="Crimson Text", color="#2F1B14"),
        showlegend=False
    )
    
    return fig

def main():
    st.title("🏠 Florida House Price Predictor")
    st.caption("Neural network trained on Redfin Florida listings · predicts above/below median (~$499,900)")
    st.divider()

    col1, col2 = st.columns([1, 2], gap="large")

    # --- INPUT SECTION ---
    with col1:
        st.subheader("Property Details")

        beds = st.number_input(
            "🛏️ Bedrooms",
            min_value=1, max_value=8, value=3, step=1,
            key="beds_input"
        )
        baths = st.number_input(
            "🚿 Bathrooms",
            min_value=1.0, max_value=8.0, value=2.0, step=0.5,
            key="baths_input"
        )
        sqft = st.number_input(
            "📐 Square Footage",
            min_value=400, max_value=8000, value=1500, step=100,
            key="sqft_input"
        )

        predict_btn = st.button("🔍 Predict Price", type="primary", use_container_width=True)

        st.divider()
        st.subheader("Quick Presets")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🏠 Cottage\n2BR·1.5BA·1000sqft", use_container_width=True):
                st.session_state.beds_input = 2
                st.session_state.baths_input = 1.5
                st.session_state.sqft_input = 1000
                st.rerun()
        with col_b:
            if st.button("🏡 Family\n4BR·2.5BA·2200sqft", use_container_width=True):
                st.session_state.beds_input = 4
                st.session_state.baths_input = 2.5
                st.session_state.sqft_input = 2200
                st.rerun()
        col_c, col_d = st.columns(2)
        with col_c:
            if st.button("🏘️ Large\n5BR·4BA·3500sqft", use_container_width=True):
                st.session_state.beds_input = 5
                st.session_state.baths_input = 4.0
                st.session_state.sqft_input = 3500
                st.rerun()
        with col_d:
            if st.button("💎 Luxury\n6BR·5.5BA·5000sqft", use_container_width=True):
                st.session_state.beds_input = 6
                st.session_state.baths_input = 5.5
                st.session_state.sqft_input = 5000
                st.rerun()

    # --- RESULTS SECTION ---
    with col2:
        st.subheader("Appraisal Results")

        if predict_btn:
            min_price, max_price, predicted_price = get_price_range(beds, baths, sqft)

            if predicted_price:
                _, model_prob = _run_model(beds, baths, sqft)
                model_data = load_model()
                is_above = model_prob >= 0.5
                classification = "Above Median" if is_above else "Below Median"
                confidence_pct = abs(model_prob - 0.5) * 200

                # Main price metric
                st.metric("Estimated Price", f"${predicted_price:,.0f}",
                          delta=f"{classification} · {confidence_pct:.1f}% confidence")

                # Range and threshold info
                col_r1, col_r2 = st.columns(2)
                with col_r1:
                    st.metric("Price Range", f"${min_price:,.0f} – ${max_price:,.0f}")
                with col_r2:
                    st.metric("Median Threshold", f"${model_data['price_threshold']:,.0f}")

                # Category badge
                category_name, category_details = categorize_price(predicted_price)
                st.info(f"{category_details['icon']} **{category_name}** — {category_details['desc']}")
                st.write("Expected features: " + " · ".join(category_details.get('features', [])))

                st.divider()

                # Key metrics row
                price_per_sqft = predicted_price / sqft
                range_percent = ((max_price - min_price) / predicted_price) * 100
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("$/sqft", f"${price_per_sqft:,.0f}")
                m2.metric("Range/sqft", f"${min_price/sqft:.0f}–${max_price/sqft:.0f}")
                m3.metric("sqft/bed", f"{sqft/beds:,.0f}")
                m4.metric("Uncertainty", f"±{range_percent:.1f}%")

                st.divider()
                st.subheader("📈 Charts")

                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    st.plotly_chart(create_comparison_chart(beds, baths, sqft, predicted_price), use_container_width=True)
                with chart_col2:
                    st.plotly_chart(create_luxury_market_categories_chart(predicted_price), use_container_width=True)

                st.plotly_chart(create_luxury_price_range_chart(min_price, max_price, predicted_price), use_container_width=True)

                st.divider()
                st.subheader("💡 Insights")

                insights = []
                if price_per_sqft < 120:
                    insights.append("💰 Exceptional value per square foot")
                elif price_per_sqft > 220:
                    insights.append("💎 Ultra-premium price point")
                if range_percent < 20:
                    insights.append("🎯 High confidence prediction")
                elif range_percent > 35:
                    insights.append("⚠️ Wider uncertainty — unique configuration")
                if beds >= 5:
                    insights.append("👑 Estate-level accommodations")
                elif beds >= 4:
                    insights.append("👨‍👩‍👧‍👦 Great for large families")
                if baths >= 4:
                    insights.append("🛁 Spa-level bathroom amenities")
                elif baths >= 3:
                    insights.append("🚿 Premium bathroom count")
                if sqft >= 3500:
                    insights.append("🏰 Mansion-class living space")
                elif sqft < 1000:
                    insights.append("🏡 Compact / efficient layout")
                if predicted_price >= 1500000:
                    insights.append("💎 Ultra-luxury tier")
                elif predicted_price >= 800000:
                    insights.append("🏰 Luxury tier")
                elif predicted_price >= 500000:
                    insights.append("🏛️ Premium market segment")

                for insight in insights:
                    st.write(insight)

                st.divider()
                st.subheader("🔍 What-If Analysis")

                scenarios = [
                    {"name": "Current", "beds": beds, "baths": baths, "sqft": sqft},
                    {"name": "+1 Bed", "beds": beds + 1, "baths": baths, "sqft": sqft},
                    {"name": "+0.5 Bath", "beds": beds, "baths": baths + 0.5, "sqft": sqft},
                    {"name": "+200 sqft", "beds": beds, "baths": baths, "sqft": sqft + 200},
                    {"name": "-1 Bed", "beds": max(1, beds - 1), "baths": baths, "sqft": sqft},
                ]
                scenario_data = []
                for s in scenarios:
                    s_min, s_max, s_pred = get_price_range(s["beds"], s["baths"], s["sqft"])
                    diff = s_pred - predicted_price
                    scenario_data.append({
                        "Scenario": s["name"],
                        "Predicted": f"${s_pred:,.0f}",
                        "Range": f"${s_min:,.0f} – ${s_max:,.0f}",
                        "Change": f"${diff:+,.0f}",
                        "% Change": f"{diff/predicted_price*100:+.1f}%" if predicted_price else "—",
                    })
                st.dataframe(pd.DataFrame(scenario_data), use_container_width=True, hide_index=True)

            else:
                st.error("Unable to calculate estimate.")

        else:
            st.info("Configure property details on the left and click **Predict Price**.")
            st.subheader("Sample Predictions")
            sample_properties = [
                {"desc": "🏠 Cottage",       "beds": 2, "baths": 1,   "sqft": 900},
                {"desc": "🏡 Family Home",   "beds": 3, "baths": 2,   "sqft": 1600},
                {"desc": "🏘️ Premium Home", "beds": 4, "baths": 3,   "sqft": 2400},
                {"desc": "🏰 Large Estate",  "beds": 5, "baths": 4,   "sqft": 3500},
            ]
            for prop in sample_properties:
                s_min, s_max, s_pred = get_price_range(prop["beds"], prop["baths"], prop["sqft"])
                cat_name, cat_details = categorize_price(s_pred)
                st.write(f"**{prop['desc']}** — ${s_pred:,.0f}  ·  {cat_details['icon']} {cat_name}")
                st.caption(f"Range: ${s_min:,.0f} – ${s_max:,.0f}  ·  {prop['beds']}BR {prop['baths']}BA {prop['sqft']:,}sqft")

    st.divider()
    with st.expander("ℹ️ How the model works"):
        st.markdown("""
        **Model**: 3-layer sigmoid neural network (3 → 5 → 5 → 1)

        **Inputs**: Bedrooms, Bathrooms, Square Footage (z-score normalized)

        **Output**: Probability of being above the median price (~$499,900)

        The dollar estimate is derived from training-set class statistics:
        - **Above median** class: mean ≈ $720K, std ≈ $158K
        - **Below median** class: mean ≈ $344K, std ≈ $116K

        Trained on ~8,100 Redfin Florida listings (IQR outlier-cleaned).
        """)

    st.caption("⚠️ Estimates are for informational purposes only and are not certified appraisals.")

if __name__ == "__main__":
    main()