param(
    [ValidateRange(1024, 65000)]
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$webRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'web')).Path
if (!(Test-Path -LiteralPath (Join-Path $webRoot 'index.html') -PathType Leaf)) {
    throw 'Keep start.bat, serve.ps1, and the web directory together.'
}

Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

public static class ArenaServer
{
    private static readonly Dictionary<string, string> Mime = new Dictionary<string, string> {
        {".html", "text/html; charset=utf-8"}, {".css", "text/css; charset=utf-8"},
        {".mjs", "text/javascript; charset=utf-8"}, {".js", "text/javascript; charset=utf-8"},
        {".json", "application/json"}, {".csv", "text/csv; charset=utf-8"},
        {".wasm", "application/wasm"}, {".onnx", "application/octet-stream"},
        {".txt", "text/plain; charset=utf-8"}
    };

    public static TcpListener Listen(int port)
    {
        var listener = new TcpListener(IPAddress.Loopback, port);
        listener.Start();
        return listener;
    }

    public static void Run(TcpListener listener, string root)
    {
        var prefix = Path.GetFullPath(root).TrimEnd(Path.DirectorySeparatorChar)
            + Path.DirectorySeparatorChar;
        while (true) {
            var client = listener.AcceptTcpClient();
            ThreadPool.QueueUserWorkItem(_ => Handle(client, prefix));
        }
    }

    private static void Reply(Stream stream, string status, string type, byte[] body, bool head)
    {
        var header = Encoding.ASCII.GetBytes("HTTP/1.1 " + status + "\r\nContent-Type: "
            + type + "\r\nContent-Length: " + body.Length + "\r\nConnection: close"
            + "\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n\r\n");
        stream.Write(header, 0, header.Length);
        if (!head) stream.Write(body, 0, body.Length);
    }

    private static void Handle(TcpClient client, string root)
    {
        using (client) {
            client.ReceiveTimeout = client.SendTimeout = 3000;
            try {
                using (var stream = client.GetStream())
                using (var reader = new StreamReader(stream, Encoding.ASCII)) {
                    string line = reader.ReadLine();
                    if (String.IsNullOrWhiteSpace(line)) return;
                    var request = line.Split(' ');
                    if (request.Length != 3) return;
                    bool head = request[0] == "HEAD";
                    if (request[0] != "GET" && !head) {
                        Reply(stream, "405 Method Not Allowed", "text/plain", new byte[0], false);
                        return;
                    }
                    for (int i = 0; i < 96; i++) {
                        if (String.IsNullOrEmpty(reader.ReadLine())) break;
                    }
                    string location = Uri.UnescapeDataString(request[1].Split('?')[0]);
                    if (location == "/") location = "/index.html";
                    string relative = location.TrimStart('/').Replace('/', Path.DirectorySeparatorChar);
                    string path = Path.GetFullPath(Path.Combine(root, relative));
                    string type;
                    if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase)
                        || !Mime.TryGetValue(Path.GetExtension(path), out type) || !File.Exists(path)) {
                        Reply(stream, "404 Not Found", "text/plain", new byte[0], head);
                        return;
                    }
                    Reply(stream, "200 OK", type, File.ReadAllBytes(path), head);
                }
            }
            catch (IOException) { }
            catch (ArgumentException) { }
            catch (SocketException) { }
            catch (NotSupportedException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}
'@

$listener = $null
foreach ($candidate in $Port..($Port + 9)) {
    try {
        $listener = [ArenaServer]::Listen($candidate)
        $Port = $candidate
        break
    }
    catch {
        if ($_.Exception.GetBaseException() -isnot [System.Net.Sockets.SocketException]) { throw }
    }
}
if ($null -eq $listener) { throw 'No free local port was found.' }

$url = "http://127.0.0.1:$Port/"
Write-Host "AI Dodge Arena: $url"
Write-Host 'Keep this window open during the demo. Close it to stop the server.'
try {
    if (!$NoBrowser) { Start-Process $url }
    [ArenaServer]::Run($listener, $webRoot)
}
finally {
    $listener.Stop()
}
