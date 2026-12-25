use oktin_edge::{CommercialGateway, DEFAULT_MAX_ACTIVE_CONNECTIONS, EdgeServer, TenantProfile};
use oktin_ipc::default_socket_path;
use oktin_protocol::{LogLevel, oktin_log};
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

fn print_usage() {
    println!(
        "Oktin Edge v{} — Commercial IaaS API Gateway Sidecar\n\n\
         USAGE:\n\
           oktin-edge [--bind <ip:port>] [--socket <path>] [--key <token:tenant_id:rps:price>] [--max-connections <N>] [--no-auth-loopback]\n\n\
         OPTIONS:\n\
           --bind              HTTP listen address (default: 127.0.0.1:8080)\n\
           --socket            Path to Oktin Unix Domain Socket (default: $XDG_RUNTIME_DIR/oktin/oktin.sock)\n\
           --key               Register API key in format 'TOKEN:TENANT_ID:RPS:PRICE_PER_1M'\n\
                               Example: --key sk-demo-123:tenant-demo:20:1.50\n\
           --max-connections   Maximum concurrent active HTTP connections (default: {})\n\
           --no-auth-loopback  Allow unauthenticated requests from 127.0.0.1 / ::1 (ideal for OpenCode)\n",
        env!("CARGO_PKG_VERSION"),
        DEFAULT_MAX_ACTIVE_CONNECTIONS
    );
}

fn parse_flag(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        print_usage();
        return;
    }

    let bind_str = parse_flag(&args, "--bind").unwrap_or_else(|| "127.0.0.1:8080".to_string());
    let socket_path = parse_flag(&args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let max_connections = match parse_flag(&args, "--max-connections") {
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => {
                oktin_log!(
                    LogLevel::Error,
                    "oktin-edge",
                    "invalid_max_connections",
                    "Invalid --max-connections value '{raw}': must be a positive integer"
                );
                process::exit(1);
            }
        },
        None => DEFAULT_MAX_ACTIVE_CONNECTIONS,
    };

    let bind_addr: SocketAddr = match bind_str.parse() {
        Ok(addr) => addr,
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-edge",
                "invalid_bind_addr",
                "Invalid bind address '{bind_str}': {err}"
            );
            process::exit(1);
        }
    };

    let mut gateway = CommercialGateway::new(&socket_path);
    let no_auth_loopback = args.iter().any(|a| a == "--no-auth-loopback");
    if no_auth_loopback {
        gateway.set_loopback_no_auth(true);
        println!(
            "Loopback no-auth mode enabled (127.0.0.1 / ::1 requests accepted without Bearer key)"
        );
    }

    // Register API keys from --key arguments
    let mut key_count = 0;
    for (i, arg) in args.iter().enumerate() {
        if arg == "--key"
            && let Some(spec) = args.get(i + 1)
        {
            let parts: Vec<&str> = spec.split(':').collect();
            if parts.len() == 4 {
                let key = parts[0];
                let tenant_id = parts[1].to_string();
                let rps: f64 = parts[2].parse().unwrap_or(10.0);
                let price: f64 = parts[3].parse().unwrap_or(2.0);
                gateway.register_key(
                    key,
                    TenantProfile {
                        tenant_id,
                        rps_limit: rps,
                        price_per_1m_tokens: price,
                    },
                );
                key_count += 1;
            }
        }
    }

    if key_count == 0 && !no_auth_loopback {
        oktin_log!(
            LogLevel::Error,
            "oktin-edge",
            "missing_auth_config",
            "No API keys configured. Pass --key <token:tenant_id:rps:price> or --no-auth-loopback for local-only access."
        );
        process::exit(1);
    }

    let edge_server = match EdgeServer::bind(bind_addr, Arc::new(gateway)) {
        Ok(s) => s.with_max_connections(max_connections),
        Err(err) => {
            oktin_log!(
                LogLevel::Error,
                "oktin-edge",
                "bind_failed",
                "Failed to bind HTTP server on {bind_addr}: {err}"
            );
            process::exit(1);
        }
    };

    println!("Oktin Edge sidecar running on http://{bind_addr}");
    println!("Connecting to Oktin UDS: {}", socket_path.display());
    println!("Endpoints available:");
    println!("  GET  /health (and /healthz)");
    println!("  GET  /v1/models");
    println!("  POST /v1/trim");
    println!("  POST /v1/chat/completions (JSON or SSE stream)");
    println!("  GET  /v1/metering");

    if let Err(err) = edge_server.serve() {
        oktin_log!(
            LogLevel::Error,
            "oktin-edge",
            "server_stopped",
            "Edge server stopped: {err}"
        );
        process::exit(1);
    }
}
