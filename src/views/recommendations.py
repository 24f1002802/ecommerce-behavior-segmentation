import streamlit as st


def render_recommendations() -> None:
    """Render Page 6: Business Recommendations."""
    st.markdown("### Actionable Business Playbook")
    st.markdown(
        """
1. **VIP Retention (`VIP Loyalists` — 138.8k customers, $2,255 avg spend):**  
   Protect this top revenue-generating segment with early access to **Apple & Samsung** launches, priority support, and tiered loyalty perks.
2. **Convert High-Browse Shoppers (`Window-Shoppers` — 337.3k customers, 70.6 avg views):**  
   Trigger automated cart-reminder emails and time-limited discounts between **`08:00–10:00 UTC`** (peak buying hours) to lift their **15.1%** conversion rate.
3. **Re-engage High-Intent Buyers (`Direct / High-Intent` — 221.3k customers, 69.8% conversion):**  
   These users know what they want and convert fast (`7.4` views) but have higher recency (`28.5` days). Send targeted cross-sell and replenishment campaigns to bring them back sooner.
4. **Fix Data Pipeline Monitoring:**  
   Add automated alerting for zero-event days like **`2019-11-15`** so tracking outages do not distort downstream analytics.
        """
    )
