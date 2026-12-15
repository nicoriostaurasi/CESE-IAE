#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include <vector>

#include "dl_model_base.hpp"
#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "mbedtls/sha256.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "mdns.h"
#if __has_include("wifi_credentials.h")
#include "wifi_credentials.h"
#else
#include "wifi_credentials.example.h"
#endif

namespace {
constexpr int side = 32;
constexpr int pixels = side * side;
constexpr int rgb_bytes = pixels * 3;
constexpr int classes = 100;
constexpr char tag[] = "iae";
constexpr char hostname[] = "cese-iae";


struct Slot {
    const char *name;
    const char *partition;
    size_t bytes;
    const char *digest;
    bool ready = false;
};
Slot slots[] = {
    {"bronce", "modelo_bronce", 94528, "1ef97f60cc4ff49f0be9ea5285a99667d5b327eec3ebe853f5350f2e5b9c397f"},
    {"plata", "modelo_plata", 92080, "9f5b91c7e4d8f0fe5e143476922e45f583159c7423ca451f03cbd4dcaa219e2a"},
    {"oro", "modelo_oro", 51728, "7adde053693031ad74756b07f95dd5a76b8d07f2b95c703471183cc380174e38"},
};

std::unique_ptr<dl::Model> model;
Slot *active = nullptr;
std::array<uint8_t, 4096> buffer;
nvs_handle_t settings{};
extern const uint8_t index_start[] asm("_binary_index_html_start");
extern const uint8_t index_end[] asm("_binary_index_html_end");

const esp_partition_t *partition(const char *name)
{
    return esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, name);
}

bool matches(const esp_partition_t *part, const Slot &slot)
{
    if (!part || part->size < slot.bytes) {
        return false;
    }

    mbedtls_sha256_context context;
    mbedtls_sha256_init(&context);
    bool ok = mbedtls_sha256_starts(&context, 0) == 0;
    for (size_t offset = 0; ok && offset < slot.bytes; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), slot.bytes - offset);
        ok = esp_partition_read(part, offset, buffer.data(), size) == ESP_OK
             && mbedtls_sha256_update(&context, buffer.data(), size) == 0;
    }
    unsigned char hash[32];
    ok = ok && mbedtls_sha256_finish(&context, hash) == 0;
    mbedtls_sha256_free(&context);
    if (!ok) {
        return false;
    }
    char hex[65];
    for (size_t i = 0; i < sizeof(hash); ++i) {
        std::snprintf(hex + 2 * i, 3, "%02x", static_cast<unsigned>(hash[i]));
    }
    return std::strcmp(hex, slot.digest) == 0;
}

bool activate(Slot &slot)
{
    if (!slot.ready) {
        return false;
    }
    if (heap_caps_get_total_size(MALLOC_CAP_SPIRAM) == 0) {
        ESP_LOGE(tag, "ESP-DL necesita PSRAM. Revisá el modo de PSRAM de la placa.");
        return false;
    }
    if (active == &slot) {
        return true;
    }

    model.reset();
    active = nullptr;
    std::unique_ptr<dl::Model> next(new (std::nothrow) dl::Model(
        slot.partition, fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 0,
        dl::MEMORY_MANAGER_GREEDY, nullptr, false));
    if (!next || !next->get_fbs_model()) {
        return false;
    }
    auto &inputs = next->get_inputs();
    auto &outputs = next->get_outputs();
    if (inputs.size() != 1 || outputs.size() != 1) {
        return false;
    }
    auto *in = inputs.begin()->second;
    auto *out = outputs.begin()->second;
    if (!in || !out || !in->get_element_ptr() || !out->get_element_ptr()
        || in->get_dtype() != dl::DATA_TYPE_INT8 || out->get_dtype() != dl::DATA_TYPE_INT8
        || in->get_shape() != std::vector<int>{1, side, side, 3} || out->get_size() != classes) {
        return false;
    }

    model = std::move(next);
    active = &slot;
    ESP_LOGI(tag, "Modelo activo: %s", slot.name);
    return true;
}

void remember_active()
{
    if (active && nvs_set_str(settings, "model", active->name) == ESP_OK) {
        nvs_commit(settings);
    }
}

Slot *requested_slot(httpd_req_t *req)
{
    char query[48];
    char name[20];
    if (httpd_req_get_url_query_str(req, query, sizeof query) != ESP_OK
        || httpd_query_key_value(query, "model", name, sizeof name) != ESP_OK) {
        return nullptr;
    }
    for (auto &slot : slots) {
        if (std::strcmp(slot.name, name) == 0) {
            return &slot;
        }
    }
    return nullptr;
}

esp_err_t json(httpd_req_t *req, const char *body)
{
    httpd_resp_set_type(req, "application/json; charset=utf-8");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_sendstr(req, body);
}

esp_err_t page(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, reinterpret_cast<const char *>(index_start), index_end - index_start);
}

esp_err_t status(httpd_req_t *req)
{
    char body[320];
    std::snprintf(body, sizeof body,
                  "{\"active\":\"%s\",\"models\":{"
                  "\"bronce\":%s,\"plata\":%s,\"oro\":%s}}",
                  active ? active->name : "", slots[0].ready ? "true" : "false",
                  slots[1].ready ? "true" : "false", slots[2].ready ? "true" : "false");
    return json(req, body);
}

esp_err_t select_model(httpd_req_t *req)
{
    auto *slot = requested_slot(req);
    if (!slot || !slot->ready) {
        return httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "Modelo no disponible.");
    }

    auto *previous = active;
    if (!activate(*slot)) {
        if (previous) {
            activate(*previous);
        }
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "ESP-DL no pudo cargar el modelo.");
    }
    remember_active();
    return status(req);
}

bool receive(httpd_req_t *req, uint8_t *data, size_t size)
{
    while (size) {
        const int received = httpd_req_recv(req, reinterpret_cast<char *>(data), size);
        if (received <= 0) {
            return false;
        }
        data += received;
        size -= received;
    }
    return true;
}

esp_err_t upload_model(httpd_req_t *req)
{
    auto *slot = requested_slot(req);
    if (!slot || req->content_len != slot->bytes) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "El archivo no tiene el tamano del modelo oficial.");
    }

    const auto *stage = partition("modelo_tmp");
    const auto *dest = partition(slot->partition);
    if (!stage || !dest || stage->size < slot->bytes || dest->size < slot->bytes
        || esp_partition_erase_range(stage, 0, stage->size) != ESP_OK) {
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "No se pudo preparar la flash.");
    }

    for (size_t offset = 0; offset < slot->bytes; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), slot->bytes - offset);
        if (!receive(req, buffer.data(), size)) {
            return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Transferencia incompleta.");
        }
        if (esp_partition_write(stage, offset, buffer.data(), size) != ESP_OK) {
            return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "No se pudo escribir el archivo.");
        }
    }
    if (!matches(stage, *slot)) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "El SHA-256 no coincide con el entregable.");
    }

    // Un modelo oficial que ya está presente no necesita volver a escribirse.
    if (slot->ready) {
        return status(req);
    }
    if (esp_partition_erase_range(dest, 0, dest->size) != ESP_OK) {
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "No se pudo preparar el destino.");
    }
    for (size_t offset = 0; offset < slot->bytes; offset += buffer.size()) {
        const size_t size = std::min(buffer.size(), slot->bytes - offset);
        if (esp_partition_read(stage, offset, buffer.data(), size) != ESP_OK
            || esp_partition_write(dest, offset, buffer.data(), size) != ESP_OK) {
            return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "No se pudo guardar el modelo.");
        }
    }
    slot->ready = matches(dest, *slot);
    if (!slot->ready) {
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Fallo de verificacion en flash.");
    }
    if (!active && activate(*slot)) {
        remember_active();
    }
    return status(req);
}

esp_err_t infer(httpd_req_t *req)
{
    if (req->content_len != rgb_bytes) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Se esperan exactamente 3072 bytes RGB.");
    }
    if (!active || !model) {
        httpd_resp_set_status(req, "503 Service Unavailable");
        return httpd_resp_sendstr(req, "Selecciona un modelo disponible.");
    }
    if (!receive(req, buffer.data(), rgb_bytes)) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Imagen incompleta.");
    }

    constexpr float mean[] = {0.5071f, 0.4865f, 0.4409f};
    constexpr float stddev[] = {0.2673f, 0.2564f, 0.2762f};
    auto *in = model->get_inputs().begin()->second;
    auto *input = static_cast<int8_t *>(in->get_element_ptr());
    const float input_scale = std::ldexp(1.f, -static_cast<int>(in->exponent));
    for (int i = 0; i < rgb_bytes; ++i) {
        const int c = i % 3;
        const float normalized = (buffer[i] / 255.f - mean[c]) / stddev[c];
        input[i] = static_cast<int8_t>(std::clamp(std::nearbyint(normalized * input_scale), -128.f, 127.f));
    }
    const int64_t start = esp_timer_get_time();
    model->run();
    const int64_t us = esp_timer_get_time() - start;
    auto *out = model->get_outputs().begin()->second;
    const auto *logits = static_cast<const int8_t *>(out->get_element_ptr());
    const float scale = std::ldexp(1.f, static_cast<int>(out->exponent));

    std::array<int, classes> order;
    for (int i = 0; i < classes; ++i) {
        order[i] = i;
    }
    std::partial_sort(order.begin(), order.begin() + 3, order.end(), [logits](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    float total = 0.f;
    for (int i = 0; i < classes; ++i) {
        total += std::exp((logits[i] - logits[order[0]]) * scale);
    }
    char body[320];
    std::snprintf(body, sizeof body,
                  "{\"model\":\"%s\",\"latency_ms\":%.3f,\"top\":["
                  "{\"id\":%d,\"prob\":%.6f},{\"id\":%d,\"prob\":%.6f},{\"id\":%d,\"prob\":%.6f}]}",
                  active->name, us / 1000.0,
                  order[0], 1.0 / total,
                  order[1], std::exp((logits[order[1]] - logits[order[0]]) * scale) / total,
                  order[2], std::exp((logits[order[2]] - logits[order[0]]) * scale) / total);
    return json(req, body);
}

void wifi_event(void *, esp_event_base_t base, int32_t id, void *data)
{
    if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        const auto *event = static_cast<const ip_event_got_ip_t *>(data);
        ESP_LOGI(tag, "Web: http://%s.local/ | IP: http://" IPSTR "/",
                 hostname, IP2STR(&event->ip_info.ip));
        return;
    }
    if (id == WIFI_EVENT_STA_DISCONNECTED) {
        const auto *event = static_cast<const wifi_event_sta_disconnected_t *>(data);
        ESP_LOGW(tag, "Wi-Fi desconectado (motivo %u). Reconectando.", unsigned(event->reason));
    }
    const auto err = esp_wifi_connect();
    if (err != ESP_OK) {
        ESP_LOGW(tag, "Wi-Fi: %s", esp_err_to_name(err));
    }
}

void start_wifi()
{
    using wifi_credentials::ssid;
    using wifi_credentials::password;
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    auto *station = esp_netif_create_default_wifi_sta();
    ESP_ERROR_CHECK(station ? ESP_OK : ESP_FAIL);
    ESP_ERROR_CHECK(esp_netif_set_hostname(station, hostname));

    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    wifi_config_t config{};
    std::memcpy(config.sta.ssid, ssid, sizeof ssid - 1);
    std::memcpy(config.sta.password, password, sizeof password - 1);
    config.sta.threshold.authmode = password[0] ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &config));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_START, wifi_event, nullptr));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, wifi_event, nullptr));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, nullptr));

    esp_err_t mdns_status = mdns_init();
    if (mdns_status == ESP_OK) {
        mdns_status = mdns_hostname_set(hostname);
        if (mdns_status == ESP_OK) {
            mdns_status = mdns_service_add("Demo CIFAR-100", "_http", "_tcp", 80, nullptr, 0);
        }
    }
    if (mdns_status != ESP_OK) {
        ESP_LOGW(tag, "mDNS: %s. Usá la IP del monitor.", esp_err_to_name(mdns_status));
    }
    ESP_LOGI(tag, "Conectando a Wi-Fi %s", ssid);
    ESP_ERROR_CHECK(esp_wifi_start());
}

void start_http()
{
    httpd_handle_t server = nullptr;
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.stack_size = 12288;
    config.lru_purge_enable = true;
    ESP_ERROR_CHECK(httpd_start(&server, &config));
    const httpd_uri_t routes[] = {
        {.uri = "/", .method = HTTP_GET, .handler = page, .user_ctx = nullptr},
        {.uri = "/api/models", .method = HTTP_GET, .handler = status, .user_ctx = nullptr},
        {.uri = "/api/select", .method = HTTP_POST, .handler = select_model, .user_ctx = nullptr},
        {.uri = "/api/upload", .method = HTTP_POST, .handler = upload_model, .user_ctx = nullptr},
        {.uri = "/api/infer", .method = HTTP_POST, .handler = infer, .user_ctx = nullptr},
    };
    for (const auto &route : routes) {
        ESP_ERROR_CHECK(httpd_register_uri_handler(server, &route));
    }
}
}  // namespace

extern "C" void app_main()
{
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(nvs_open("iae", NVS_READWRITE, &settings));
    char saved[20]{};
    size_t length = sizeof saved;
    nvs_get_str(settings, "model", saved, &length);
    for (auto &slot : slots) {
        slot.ready = matches(partition(slot.partition), slot);
    }
    for (auto &slot : slots) {
        if (slot.ready && std::strcmp(slot.name, saved) == 0) {
            activate(slot);
            break;
        }
    }
    for (auto it = std::rbegin(slots); !active && it != std::rend(slots); ++it) {
        if (it->ready) {
            activate(*it);
        }
    }
    if (wifi_credentials::ssid[0] == '\0') {
        ESP_LOGW(tag, "Configurá la red en main/wifi_credentials.h y volvé a flashear.");
        return;
    }
    start_wifi();
    start_http();

}
