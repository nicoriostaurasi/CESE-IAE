#pragma once

namespace wifi_credentials {
inline constexpr char ssid[] = "";
inline constexpr char password[] = "";

static_assert(sizeof ssid <= 33, "Wi-Fi SSID must contain up to 32 bytes");
static_assert(sizeof password == 1 || (sizeof password >= 9 && sizeof password <= 64),
              "Wi-Fi password must be empty or contain 8 to 63 bytes");
}
