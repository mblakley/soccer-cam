package org.soccercam.livesender;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.LinkAddress;
import android.net.LinkProperties;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.net.NetworkRequest;
import android.net.RouteInfo;
import java.io.IOException;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Socket;

/**
 * Only the phone's Wi-Fi, or only its mobile data, whichever of the two Android prefers. At a field the phone needs both at once:
 * the camera is on a Wi-Fi without internet, and the stream leaves over mobile data.
 */
final class PhoneRoute extends ConnectivityManager.NetworkCallback implements Route {
    private static final long WAIT_MS = 10_000;

    private final ConnectivityManager manager;
    private final boolean mobile;
    private Network network;
    private boolean closed;

    PhoneRoute(Context context, boolean mobile) {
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

    /** The network itself, once there is one: for a web call that has to go this way. */
    synchronized Network network() throws IOException {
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

    /**
     * True when connections can be tied to a Wi-Fi: the phone is on one, and no VPN is in the way. Then the camera is reached over
     * it even when Android prefers mobile data.
     */
    @SuppressWarnings("deprecation")
    static boolean onWifi(Context context) {
        ConnectivityManager manager = context.getSystemService(ConnectivityManager.class);
        boolean wifi = false;
        for (Network network : manager.getAllNetworks()) {
            NetworkCapabilities can = manager.getNetworkCapabilities(network);
            if (can != null && can.hasTransport(NetworkCapabilities.TRANSPORT_VPN)) {
                return false;
            }
            wifi |= can != null && can.hasTransport(NetworkCapabilities.TRANSPORT_WIFI);
        }
        return wifi;
    }

    /** The address of the router of the network this way goes over: on a travel router's Wi-Fi, the travel router. */
    String gateway() throws IOException {
        LinkProperties link = manager.getLinkProperties(network());
        if (link != null) {
            for (RouteInfo route : link.getRoutes()) {
                InetAddress gateway = route.getGateway();
                if (route.isDefaultRoute() && gateway instanceof Inet4Address && !gateway.isAnyLocalAddress()) {
                    return gateway.getHostAddress();
                }
            }
        }
        throw new IOException("This Wi-Fi names no router");
    }

    /** The phone's own address on this network, with the size of the network. */
    LinkAddress address() throws IOException {
        LinkProperties link = manager.getLinkProperties(network());
        if (link != null) {
            for (LinkAddress address : link.getLinkAddresses()) {
                if (address.getAddress() instanceof Inet4Address) {
                    return address;
                }
            }
        }
        throw new IOException("This Wi-Fi gave the phone no address");
    }

    /** Sends a datagram socket over this network. */
    void bind(java.net.DatagramSocket socket) throws IOException {
        network().bindSocket(socket);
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
