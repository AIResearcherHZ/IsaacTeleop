// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ws_client.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>

#include <cstring>
#include <netdb.h>
#include <poll.h>
#include <random>
#include <sstream>
#include <unistd.h>

namespace plugins
{
namespace imu_posture
{

namespace
{

std::string random_websocket_key()
{
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<int> dist(0, 63);
    std::string key(22, 'A');
    for (auto& c : key)
        c = b64[dist(rng)];
    return key + "==";
}

} // namespace

WsClient::~WsClient()
{
    close();
}

void WsClient::close()
{
    if (fd_ >= 0)
    {
        ::close(fd_);
        fd_ = -1;
    }
    fragment_buffer_.clear();
    fragment_opcode_ = 0;
}

bool WsClient::connect(const std::string& host, uint16_t port, const std::string& path)
{
    close();

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || res == nullptr)
        return false;

    int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0)
    {
        freeaddrinfo(res);
        return false;
    }
    if (::connect(fd, res->ai_addr, res->ai_addrlen) != 0)
    {
        freeaddrinfo(res);
        ::close(fd);
        return false;
    }
    freeaddrinfo(res);
    fd_ = fd;

    std::ostringstream request;
    request << "GET " << path << " HTTP/1.1\r\n"
            << "Host: " << host << ":" << port << "\r\n"
            << "Upgrade: websocket\r\n"
            << "Connection: Upgrade\r\n"
            << "Sec-WebSocket-Key: " << random_websocket_key() << "\r\n"
            << "Sec-WebSocket-Version: 13\r\n\r\n";
    const std::string request_str = request.str();
    if (!send_all(reinterpret_cast<const uint8_t*>(request_str.data()), request_str.size()))
    {
        close();
        return false;
    }

    std::string response;
    uint8_t byte = 0;
    while (response.find("\r\n\r\n") == std::string::npos)
    {
        if (response.size() > 16384 || !read_exact(&byte, 1))
        {
            close();
            return false;
        }
        response.push_back(static_cast<char>(byte));
    }
    if (response.find(" 101 ") == std::string::npos)
    {
        close();
        return false;
    }
    return true;
}

bool WsClient::read_exact(uint8_t* buf, size_t size)
{
    size_t got = 0;
    while (got < size)
    {
        ssize_t n = ::recv(fd_, buf + got, size - got, 0);
        if (n <= 0)
            return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

bool WsClient::send_all(const uint8_t* data, size_t size)
{
    size_t sent = 0;
    while (sent < size)
    {
        ssize_t n = ::send(fd_, data + sent, size - sent, MSG_NOSIGNAL);
        if (n <= 0)
            return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool WsClient::send_frame(uint8_t opcode, const uint8_t* payload, size_t size)
{
    std::vector<uint8_t> frame;
    frame.reserve(size + 14);
    frame.push_back(static_cast<uint8_t>(0x80 | opcode));

    if (size < 126)
    {
        frame.push_back(static_cast<uint8_t>(0x80 | size));
    }
    else if (size <= 0xFFFF)
    {
        frame.push_back(0x80 | 126);
        frame.push_back(static_cast<uint8_t>(size >> 8));
        frame.push_back(static_cast<uint8_t>(size & 0xFF));
    }
    else
    {
        frame.push_back(0x80 | 127);
        for (int shift = 56; shift >= 0; shift -= 8)
            frame.push_back(static_cast<uint8_t>((static_cast<uint64_t>(size) >> shift) & 0xFF));
    }

    const uint8_t mask[4] = { 0x12, 0x34, 0x56, 0x78 };
    frame.insert(frame.end(), mask, mask + 4);
    for (size_t i = 0; i < size; ++i)
        frame.push_back(payload[i] ^ mask[i % 4]);

    return send_all(frame.data(), frame.size());
}

bool WsClient::send_binary(const uint8_t* data, size_t size)
{
    if (fd_ < 0)
        return false;
    if (!send_frame(0x2, data, size))
    {
        close();
        return false;
    }
    return true;
}

int WsClient::read_frame(uint8_t& opcode, bool& fin, std::vector<uint8_t>& payload)
{
    uint8_t header[2];
    if (!read_exact(header, 2))
        return -1;
    fin = (header[0] & 0x80) != 0;
    opcode = header[0] & 0x0F;
    const bool masked = (header[1] & 0x80) != 0;
    uint64_t length = header[1] & 0x7F;

    if (length == 126)
    {
        uint8_t ext[2];
        if (!read_exact(ext, 2))
            return -1;
        length = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
    }
    else if (length == 127)
    {
        uint8_t ext[8];
        if (!read_exact(ext, 8))
            return -1;
        length = 0;
        for (int i = 0; i < 8; ++i)
            length = (length << 8) | ext[i];
    }
    if (length > (1ull << 24))
        return -1;

    uint8_t mask[4] = { 0, 0, 0, 0 };
    if (masked && !read_exact(mask, 4))
        return -1;

    payload.resize(length);
    if (length > 0 && !read_exact(payload.data(), length))
        return -1;
    if (masked)
    {
        for (size_t i = 0; i < payload.size(); ++i)
            payload[i] ^= mask[i % 4];
    }
    return 0;
}

int WsClient::poll_binary(std::vector<uint8_t>& out, int timeout_ms)
{
    if (fd_ < 0)
        return -1;

    while (true)
    {
        pollfd pfd{};
        pfd.fd = fd_;
        pfd.events = POLLIN;
        const int ready = ::poll(&pfd, 1, timeout_ms);
        if (ready < 0)
        {
            close();
            return -1;
        }
        if (ready == 0)
            return 0;

        uint8_t opcode = 0;
        bool fin = false;
        std::vector<uint8_t> payload;
        if (read_frame(opcode, fin, payload) != 0)
        {
            close();
            return -1;
        }

        switch (opcode)
        {
        case 0x0:
            fragment_buffer_.insert(fragment_buffer_.end(), payload.begin(), payload.end());
            if (fin && fragment_opcode_ == 0x2)
            {
                out = std::move(fragment_buffer_);
                fragment_buffer_.clear();
                fragment_opcode_ = 0;
                return 1;
            }
            if (fin)
            {
                fragment_buffer_.clear();
                fragment_opcode_ = 0;
            }
            break;
        case 0x1:
        case 0x2:
            if (fin)
            {
                if (opcode == 0x2)
                {
                    out = std::move(payload);
                    return 1;
                }
            }
            else
            {
                fragment_opcode_ = opcode;
                fragment_buffer_ = std::move(payload);
            }
            break;
        case 0x8:
            send_frame(0x8, payload.data(), payload.size());
            close();
            return -1;
        case 0x9:
            if (!send_frame(0xA, payload.data(), payload.size()))
            {
                close();
                return -1;
            }
            break;
        default:
            break;
        }

        timeout_ms = 0;
    }
}

} // namespace imu_posture
} // namespace plugins
