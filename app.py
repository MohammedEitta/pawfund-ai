                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Dashboard totals are calculated from the latest "
                    "1,000 simulated records returned by the database."
                )

            else:

                st.info(
                    "No simulated donations yet. "
                    "Try the donation simulator above."
                )

        else:

            st.error(
                f"Could not load donation history. "
                f"HTTP {history_response.status_code}"
            )

            st.caption(history_response.text[:500])

    except requests.exceptions.RequestException as e:

        st.error(f"Could not retrieve donation history: {str(e)}")

else:

    st.warning(
        "Donation dashboard is unavailable until the database connection works."
    )


# =====================================
# 11. FOOTER
# =====================================

st.divider()

st.caption(
    "PawFund AI | AI-powered adoption support and simulated donations. "
    "No real money is collected or transferred."
)
