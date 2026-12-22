use oktin_edge::{CommercialGateway, EdgeServer, TenantProfile};
use oktin_ipc::default_socket_path;
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

fn print_usage() {
    println!(
        "Oktin Edge v{} — Commercial IaaS API Gateway Sidecar\n\n\
         USAGE:\n\
           oktin-edge [--bind <ip:port>] [--socket <path>] [--key <token:tenant_id:rps:price>] [--no-auth-loopback]\n\n\
         OPTIONS:\n\
           --bind              HTTP listen address (default: 127.0.0.1:8080)\n\
           --socket            Path to Oktin Unix Domain Socket (default: $XDG_RUNTIME_DIR/oktin.sock)\n\
           --key               Register API key in format 'TOKEN:TENANT_ID:RPS:PRICE_PER_1M'\n\
                               Example: --key sk-demo-123:tenant-demo:20:1.50\n\
           --no-auth-loopback  Allow unauthenticated requests from 127.0.0.1 / ::1 (ideal for OpenCode)\n",
        env!("CARGO_PKG_VERSION")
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

    let bind_addr: SocketAddr = match bind_str.parse() {
        Ok(addr) => addr,
        Err(err) => {
            eprintln!("Invalid bind address '{bind_str}': {err}");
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
        if arg == "--key" {
            if let Some(spec) = args.get(i + 1) {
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
    }

    if key_count == 0 && !no_auth_loopback {
        eprintln!(
            "Error: no API keys configured. Pass --key <token:tenant_id:rps:price> or --no-auth-loopback for local-only access."
        );
        process::exit(1);
    }

    let edge_server = match EdgeServer::bind(bind_addr, Arc::new(gateway)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Failed to bind HTTP server on {bind_addr}: {err}");
            process::exit(1);
        }
    };

    println!("Oktin Edge sidecar running on http://{bind_addr}");
    println!("Connecting to Oktin UDS: {}", socket_path.display());
    println!("Endpoints available:");
    println!("  GET  /healthz");
    println!("  GET  /v1/models");
    println!("  POST /v1/trim");
    println!("  POST /v1/chat/completions (JSON or SSE stream)");
    println!("  GET  /v1/metering");

    if let Err(err) = edge_server.serve() {
        eprintln!("Edge server stopped: {err}");
        process::exit(1);
    }
}
