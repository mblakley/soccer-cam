package org.soccercam.livesender;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.LinkAddress;
import android.net.LinkProperties;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.net.NetworkRequest;
import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Socket;

/**
 * Only the phone's Wi-Fi, or only its mobile data, whichever of the two Android prefers. At a field the phone needs both at once:
 * the camera is on a Wi-Fi without internet, and the stream leaves over mobile data.
 */
public final class PhoneRoute extends ConnectivityManager.NetworkCallback implements Route {
    private static final long WAIT_MS = 10_000;

    private final ConnectivityManager manager;
    private final boolean mobile;
    private Network network;
    private boolean closed;

    public PhoneRoute(Context context, boolean mobile) {
        this.mobile = mobile;
        manager = context.getSystemService(ConnectivityManager.class);
        NetworkRequest.Builder wanted = new NetworkRequest.Builder()
                .addTransportType(mobile ? NetworkCapabilities.TRANSPORT_CELLULAR : NetworkCapabilities.TRANSPORT_WIFI);
        if (mobile) {
            // Asking keeps mobile data on while the phone is on a Wi-Fi.
            manager.requestNetwork(wanted.addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET).build(), this);
        } else {
            manager.registerNetworkCallback(wanted.build(), this);
        }
    }

    @Override
    public synchronized void onAvailable(Network found) {
        network = found;
        notifyAll();
    }

    @Override
    public synchronized void onLost(Network lost) {
        if (lost.equals(network)) {
            network = null;
        }
    }

    private synchronized Network network() throws IOException {
        long until = System.nanoTime() + WAIT_MS * 1_000_000;
        while (network == null && !closed) {
            long left = (until - System.nanoTime()) / 1_000_000;
            if (left <= 0) {
                throw new IOException(mobile ? "No mobile data. Is it switched on, and is there a signal?"
                        : "This phone is not on a Wi-Fi. Join the Wi-Fi that the camera is on.");
            }
            try {
                wait(left);
            } catch (InterruptedException e) {
                closed = true;
            }
        }
        if (closed) {
            throw new IOException("Stopped");
        }
        return network;
    }

    /** The phone's own address on this network, for example 192.168.8.23. */
    public String address() throws IOException {
        LinkProperties link = manager.getLinkProperties(network());
        if (link != null) {
            for (LinkAddress address : link.getLinkAddresses()) {
                if (address.getAddress() instanceof java.net.Inet4Address) {
                    return address.getAddress().getHostAddress();
                }
            }
        }
        throw new IOException("This Wi-Fi gave the phone no address");
    }

    @Override
    public Socket connect(String host, int port, int timeoutMs) throws IOException {
        Network over = network();
        IOException last = null;
        for (InetAddress address : over.getAllByName(host)) {
            Socket socket = new Socket();
            try {
                over.bindSocket(socket);
                socket.connect(new InetSocketAddress(address, port), timeoutMs);
                refuseOther(over, socket.getLocalAddress());
                return socket;
            } catch (IOException e) {
                socket.close();
                last = e;
            }
        }
        if (vpn()) {
            // Android can forbid an app to go around a VPN.
            throw new IOException(last.getMessage() + ". A VPN such as Tailscale is on: switch it off and try again.", last);
        }
        throw last;
    }

    @SuppressWarnings("deprecation")
    private boolean vpn() {
        for (Network other : manager.getAllNetworks()) {
            NetworkCapabilities can = manager.getNetworkCapabilities(other);
            if (can != null && can.hasTransport(NetworkCapabilities.TRANSPORT_VPN)) {
                return true;
            }
        }
        return false;
    }

    /** Android has promised this network. Check it: the wrong one could cost money, or never reach the camera. */
    @SuppressWarnings("deprecation")
    private void refuseOther(Network over, InetAddress local) throws IOException {
        for (Network other : manager.getAllNetworks()) {
            LinkProperties link = other.equals(over) ? null : manager.getLinkProperties(other);
            if (link == null) {
                continue;
            }
            for (LinkAddress address : link.getLinkAddresses()) {
                if (address.getAddress().equals(local)) {
                    throw new IOException(mobile ? "Android did not use mobile data for this connection"
                            : "Android did not use the Wi-Fi for this connection");
                }
            }
        }
    }

    @Override
    public boolean mobile() {
        return mobile;
    }

    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            manager.unregisterNetworkCallback(this);
        }
        notifyAll();
    }
}
