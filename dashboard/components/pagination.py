import math
import streamlit as st


def calculate_offset(page, page_size):

    if page < 1 or page_size < 1:

        raise ValueError(
            "Page and page size must be positive."
        )

    return (page - 1) * page_size


def render_pagination(total_records, key):

    col1, col2 = st.columns(2)

    with col1:

        page_size = st.selectbox(
            "Records per page",

            options=[10, 25, 50, 100],

            index=1,

            key=f"{key}_page_size"
        )

    total_pages = max(
        1,
        math.ceil(total_records / page_size)
    )

    page_key = f"{key}_page"

    if page_key not in st.session_state:

        st.session_state[page_key] = 1

    st.session_state[page_key] = min(
        max(1, st.session_state[page_key]),
        total_pages
    )

    with col2:

        page = st.number_input(
            "Page",

            min_value=1,

            max_value=total_pages,

            step=1,

            key=page_key
        )

    offset = calculate_offset(
        page,
        page_size
    )

    first_record = (
        offset + 1
        if total_records > 0
        else 0
    )

    last_record = min(
        offset + page_size,
        total_records
    )

    st.caption(
        f"Page {page} of {total_pages} | "
        f"Records {first_record:,}–"
        f"{last_record:,} of {total_records:,}"
    )

    return page_size, offset
