from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.analysis import prepare,ttest

st.set_page_config(page_title='ZIPPTO NIGHT OWL',page_icon='🌙',layout='wide')
st.markdown(Path(__file__).with_name('styles.css').read_text(encoding='utf-8'),unsafe_allow_html=True)
st.title('🌙 ZIPPTO NIGHT OWL')
st.caption('Business Intelligence & Night Delivery Analytics · Actual supplied dataset')

@st.cache_data(show_spinner='Loading and validating original data…')
def data(): return prepare()
try: df,customers,assignments,quality,costs=data()
except Exception as e: st.error(f'Data loading failed: {e}'); st.stop()

pages=['Executive Dashboard','Night Order Analytics','Unit Economics','Experiment Analysis','Customer Analytics','Data Quality','AI Data Assistant']
page=st.sidebar.radio('Navigate',pages)
st.sidebar.markdown('### Filters')
cities=sorted(df.city.dropna().unique()); city=st.sidebar.multiselect('City',cities,default=cities)
dates=sorted(df.date.dropna().unique()); date_range=st.sidebar.date_input('Date range',value=(pd.to_datetime(dates[0]).date(),pd.to_datetime(dates[-1]).date()) if dates else None)
weeks=sorted(df.week.dropna().unique()); week=st.sidebar.multiselect('Week',weeks,default=weeks)
bands=sorted(df.hour_band.dropna().unique()); band=st.sidebar.multiselect('Hour band',bands,default=bands)
groups=sorted(df.experiment_group.dropna().unique()); group=st.sidebar.multiselect('Experiment group',groups,default=groups)
f=df[df.city.isin(city)&df.week.isin(week)&df.hour_band.isin(band)&df.experiment_group.isin(group)].copy()
if isinstance(date_range,tuple) and len(date_range)==2:
    f=f[(pd.to_datetime(f.date).dt.date>=date_range[0])&(pd.to_datetime(f.date).dt.date<=date_range[1])]
def money(v): return f'₹{v:,.0f}'
def chart(fig): st.plotly_chart(fig,use_container_width=True)

if page=='Executive Dashboard':
    st.header('Executive Dashboard')
    repeat=f.groupby('customer_id').size().gt(1).mean() if len(f) else 0
    cards=st.columns(4)
    vals=[len(f),f.gmv.sum(),f.gmv.mean() if len(f) else 0,f.contribution_margin.sum()]
    labels=['Total Orders','Total GMV','Average Order Value','Contribution Margin']
    for c,l,v in zip(cards,labels,vals): c.metric(l,f'{v:,.0f}' if 'Orders' in l else money(v))
    cards=st.columns(3)
    cards[0].metric('Margin Per Order',money(f.contribution_margin.mean() if len(f) else 0)); cards[1].metric('Repeat Customer Rate',f'{repeat:.1%}'); cards[2].metric('On-Time Delivery',f'{f.on_time.mean():.1%}' if len(f) else '—')
    a,b=st.columns(2)
    hourly=f.groupby('hour',as_index=False).agg(orders=('order_id','count'),margin=('contribution_margin','sum'))
    chart(px.bar(hourly,x='hour',y='orders',color='orders',color_continuous_scale='Purples',title='Orders by IST hour'))
    chart(px.bar(f.groupby('hour_band',as_index=False).contribution_margin.sum(),x='hour_band',y='contribution_margin',color='contribution_margin',color_continuous_scale='RdYlGn',title='Contribution margin by hour band'))
elif page=='Night Order Analytics':
    st.header('Night Order Analytics · 00:00–03:59 IST')
    n=f[f.night]; c1,c2,c3=st.columns(3); c1.metric('Night Orders',f'{len(n):,}'); c2.metric('Night Contribution',money(n.contribution_margin.sum())); c3.metric('Night Margin / Order',money(n.contribution_margin.mean() if len(n) else 0))
    h=f.groupby('hour',as_index=False).agg(orders=('order_id','count'),goods_margin=('goods_gross_margin','sum'),delivery_fee=('delivery_fee','sum'),rider=('rider_cost','sum'),packaging=('packaging_cost','sum'),store=('night_store_cost','sum'),contribution=('contribution_margin','sum'))
    chart(px.bar(h,x='hour',y='orders',title='Orders by hour (IST)',color='orders',color_continuous_scale='Purples'))
    chart(px.bar(f[f.night].groupby('city',as_index=False).agg(orders=('order_id','count'),contribution=('contribution_margin','sum')),x='city',y='contribution',color='contribution',color_continuous_scale='RdYlGn',title='Night contribution by city'))
    chart(px.bar(h,x='hour',y='contribution',color='contribution',color_continuous_scale='RdYlGn',title='Contribution by hour'))
elif page=='Unit Economics':
    st.header('Unit Economics')
    breakdown=pd.DataFrame({'Component':['Goods gross margin','Delivery fees','Rider cost','Packaging','Night store cost','Contribution margin'],'INR':[f.goods_gross_margin.sum(),f.delivery_fee.sum(),-f.rider_cost.sum(),-f.packaging_cost.sum(),-f.night_store_cost.sum(),f.contribution_margin.sum()]})
    st.dataframe(breakdown,hide_index=True,use_container_width=True); chart(px.bar(breakdown,x='Component',y='INR',color='INR',color_continuous_scale='RdYlGn',title='Contribution bridge components'))
    citytab=f.groupby('city',as_index=False).agg(orders=('order_id','count'),gmv=('gmv','sum'),discount=('discount','sum'),goods_margin=('goods_gross_margin','sum'),delivery=('delivery_fee','sum'),rider=('rider_cost','sum'),packaging=('packaging_cost','sum'),store=('night_store_cost','sum'),contribution=('contribution_margin','sum'))
    st.dataframe(citytab,use_container_width=True)
elif page=='Experiment Analysis':
    st.header('Free Delivery Experiment')
    e=f.dropna(subset=['experiment_group']); order=e.groupby(['customer_id','experiment_group']).agg(orders=('order_id','count'),aov=('gmv','mean'),cm=('contribution_margin','mean')).reset_index()
    treatment=order[order.experiment_group=='free_delivery']; control=order[order.experiment_group=='control']
    metrics=[]
    for name,col in [('Orders/customer','orders'),('AOV','aov'),('CM/order','cm')]:
        diff,p,lo,hi,_=ttest(treatment[col],control[col]); metrics.append({'Metric':name,'Free delivery mean':treatment[col].mean(),'Control mean':control[col].mean(),'Difference':diff,'95% CI low':lo,'95% CI high':hi,'p-value':p})
    st.dataframe(pd.DataFrame(metrics),hide_index=True,use_container_width=True)
    st.caption('Welch two-sample t-tests on observed assigned customers with at least one included order. This is not conversion: eligible/randomized exposure denominator is not provided. No causal claim is made without verifying assignment timing and pre-period balance.')
    chart(px.box(order,x='experiment_group',y='orders',color='experiment_group',title='Observed orders per ordering customer'))
    chart(px.line(e.groupby(['week','experiment_group'],as_index=False).agg(orders=('order_id','count'),cm=('contribution_margin','mean')),x='week',y='orders',color='experiment_group',markers=True,title='Weekly orders'))
elif page=='Customer Analytics':
    st.header('Customer Analytics')
    cust=f.groupby('customer_id').agg(orders=('order_id','count'),gmv=('gmv','sum'),night_orders=('night','sum')).reset_index()
    cust['segment']=np.select([cust.night_orders.eq(0),cust.night_orders.eq(cust.orders)],['Day only','Night only'],'Both')
    st.metric('Customers in filtered orders',f'{cust.customer_id.nunique():,}')
    chart(px.bar(cust.groupby('segment',as_index=False).agg(customers=('customer_id','count'),orders_per_customer=('orders','mean')),x='segment',y='orders_per_customer',color='segment',title='Order frequency by day/night segment'))
    st.dataframe(cust.groupby('segment',as_index=False).agg(customers=('customer_id','count'),orders_per_customer=('orders','mean'),spend_per_customer=('gmv','mean')),hide_index=True,use_container_width=True)
elif page=='Data Quality':
    st.header('Data Quality & Cleaning')
    st.dataframe(quality,use_container_width=True,hide_index=True)
    st.write('Raw dataset rows',{'orders':len(pd.read_csv(Path(__file__).resolve().parents[1]/'data/raw/orders.csv')),'customers':len(customers),'assignments':len(assignments)})
    st.write('Unmatched lookup coverage',{'missing rider hourly cost':int(df.rider_cost_per_order.isna().sum()),'missing experiment assignment':int(df.experiment_group.isna().sum()),'missing store flag':int(df.night_enabled.isna().sum())})
    st.download_button('Download cleaned orders CSV',df.to_csv(index=False).encode(), 'zippto_cleaned_orders.csv','text/csv')
else:
    st.header('AI Data Assistant')
    q=st.text_input('Ask a question about the data',placeholder='Are night orders profitable?')
    if q:
        nq=q.lower(); n=f[f.night]
        if 'profitable' in nq or 'profit' in nq: st.write(f"Night orders in current filters generated {money(n.contribution_margin.sum())} total contribution ({money(n.contribution_margin.mean() if len(n) else 0)} per order) across {len(n):,} orders. This is a direct calculation from the supplied cost rules.")
        elif 'most' in nq and ('city' in nq or 'loss' in nq):
            t=n.groupby('city').contribution_margin.sum().sort_values(); st.write(f"Lowest night contribution city: **{t.index[0]}**, {money(t.iloc[0])}.") if len(t) else st.info('No night orders match filters.')
        elif 'hour' in nq: 
            t=f.groupby('hour').size().sort_values(ascending=False); st.write(f"Highest order volume: hour {int(t.index[0]):02d}:00 with {int(t.iloc[0]):,} orders.") if len(t) else st.info('No orders match filters.')
        elif 'frequency' in nq or 'free delivery' in nq:
            st.write('Experiment metrics on the Experiment Analysis page use observed customers with orders; conversion cannot be measured because an exposure/eligible-user denominator is absent.')
        elif 'city' in nq:
            t=n[n.night].groupby('city').contribution_margin.sum().sort_values(ascending=False); st.write(f"Highest night contribution: **{t.index[0]}**, {money(t.iloc[0])}.") if len(t) else st.info('No night orders match filters.')
        else: st.info('Supported topics: night profitability, city night losses, order volume by hour, and free-delivery frequency. Answers are calculated from the current filtered data.')
st.divider(); st.download_button('Download filtered analytical results CSV',f.to_csv(index=False).encode(),'zippto_filtered_analysis.csv','text/csv')
