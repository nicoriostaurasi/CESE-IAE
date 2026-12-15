idf_component_register(
    SRCS "main.cpp"
    PRIV_REQUIRES esp_http_server esp_wifi esp_netif esp_event esp_partition nvs_flash esp_timer mbedtls
    EMBED_FILES "web/index.html"
)
foreach(level IN ITEMS bronce plata oro)
    set(model "${PROJECT_DIR}/models/${level}.espdl")
    if(EXISTS "${model}")
        esptool_py_flash_to_partition(flash "modelo_${level}" "${model}")
    endif()
endforeach()
